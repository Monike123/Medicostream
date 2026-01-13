import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_curve
import xgboost as xgb
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
import seaborn as sns
import psutil

# ==========================================
# 1. Configuration
# ==========================================
class Config:
    IMAGE_DIR = r"d:\Medicostream\Image_data"
    SYNCED_CSV_PATH = r"d:\Medicostream\Image_csv_sync_Output\final_synced_data.csv"
    OUTPUT_DIR = r"d:\Medicostream\model_outputs"
    BATCH_SIZE = 32
    ACCUMULATION_STEPS = 2
    LEARNING_RATE = 2e-4
    NUM_EPOCHS = 7
    IMG_SIZE = 224
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_FOCAL_LOSS = True
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    USE_BALANCED_SAMPLER = True
    TABULAR_FEATURES = ['patient_age', 'view_position_PA', 'view_position_AP', 'gender_M', 'gender_F']
    UNFREEZE_SCHEDULE = {
        0: 'Classifier Only',
        2: 'Unfreeze Layer 4',
        5: 'Unfreeze Layer 3+4'
    }

    def __init__(self):
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        print(f"Configuration Loaded. Device: {self.DEVICE}")

config = Config()

# ==========================================
# 2. Data Preparation
# ==========================================
def load_and_preprocess_data():
    print("Loading Data...")
    df = pd.read_csv(config.SYNCED_CSV_PATH)
    
    df['label_list'] = df['finding_labels'].apply(lambda x: x.split('|') if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    labels = mlb.fit_transform(df['label_list'])
    label_classes = mlb.classes_
    df = pd.concat([df, pd.DataFrame(labels, columns=label_classes)], axis=1)
    
    if 'view_position' in df.columns:
        df['view_position_PA'] = (df['view_position'].str.upper() == 'PA').astype(int)
        df['view_position_AP'] = (df['view_position'].str.upper() == 'AP').astype(int)
    else: df['view_position_PA'] = 0; df['view_position_AP'] = 0

    if 'gender' in df.columns:
        df['gender_M'] = (df['gender'].str.upper().str.startswith('M')).astype(int)
        df['gender_F'] = (df['gender'].str.upper().str.startswith('F')).astype(int)
    else: df['gender_M'] = 0; df['gender_F'] = 0
        
    scaler = StandardScaler()
    df['patient_age'] = pd.to_numeric(df['patient_age'], errors='coerce').fillna(0)
    df['patient_age'] = scaler.fit_transform(df[['patient_age']])

    pids = df['patient_id'].unique()
    train_pids, val_pids = train_test_split(pids, test_size=0.2, random_state=config.SEED)
    return df[df['patient_id'].isin(train_pids)].reset_index(drop=True), \
           df[df['patient_id'].isin(val_pids)].reset_index(drop=True), \
           label_classes

def create_balanced_sampler(df, label_classes):
    is_disease = df[label_classes].sum(axis=1) > 0
    w_d = len(df) / (is_disease.sum() + 1e-5)
    w_n = len(df) / ((~is_disease).sum() + 1e-5)
    w = np.where(is_disease, w_d, w_n)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w))

# ==========================================
# 3. XGBoost Baseline
# ==========================================
def train_xgboost(train_df, val_df, label_classes):
    print("\n" + "="*30 + "\nCOMPONENT 3: XGBOOST BASELINE\n" + "="*30)
    X_train = train_df[config.TABULAR_FEATURES]; y_train = train_df[label_classes]
    X_val = val_df[config.TABULAR_FEATURES]; y_val = val_df[label_classes]
    
    auc_scores = []
    for cls in label_classes:
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, device=config.DEVICE)
        clf.fit(X_train, y_train[cls])
        preds = clf.predict_proba(X_val)[:, 1]
        try: auc_scores.append(roc_auc_score(y_val[cls], preds))
        except: pass
    
    print(f"XGBoost Mean AUC: {np.mean(auc_scores):.4f}")
    with open(os.path.join(config.OUTPUT_DIR, "xgboost_metrics.txt"), "w") as f:
        f.write(f"Mean AUC: {np.mean(auc_scores):.4f}")

# ==========================================
# 4. Hybrid Model
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma
    def forward(self, x, y):
        bce = F.binary_cross_entropy_with_logits(x, y, reduction='none')
        pt = torch.exp(-bce)
        return (self.alpha * (1-pt)**self.gamma * bce).mean()

class ImprovedHybridNet(nn.Module):
    def __init__(self, n_classes, n_tab):
        super().__init__()
        self.resnet = models.resnet50(pretrained=True)
        for p in self.resnet.parameters(): p.requires_grad = False
        self.resnet.fc = nn.Identity()
        self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU())
        self.clf = nn.Sequential(nn.Linear(2048+32, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, n_classes))
        
    def forward(self, i, t): return self.clf(torch.cat((self.resnet(i), self.tab(t)), 1))
    
    def unfreeze(self, layers):
        if not layers: return
        print(f"Unfreezing: {layers}")
        if 'layer4' in layers: 
            for p in self.resnet.layer4.parameters(): p.requires_grad = True
        if 'layer3' in layers: 
            for p in self.resnet.layer3.parameters(): p.requires_grad = True

# ==========================================
# 5. Plotting (COMPREHENSIVE)
# ==========================================
def plot_all_metrics(history, y_true, y_pred, classes, save_dir):
    epochs = range(1, len(history['val_auc']) + 1)
    
    # 1. Simple History
    plt.figure(); plt.plot(history['train_loss']); plt.title('Loss'); plt.savefig(os.path.join(save_dir, 'training_loss_simple.png')); plt.close()
    
    # 2. Detailed Loss & Acc
    plt.figure(figsize=(12, 5))
    plt.subplot(1,2,1); plt.plot(epochs, history['train_loss'], 'b-o'); plt.title('Training Loss'); plt.grid(True)
    plt.subplot(1,2,2); plt.plot(epochs, [x*100 for x in history['val_acc']], 'g-s'); plt.title('Val Accuracy %'); plt.grid(True)
    plt.savefig(os.path.join(save_dir, '01_loss_accuracy_detailed.png')); plt.close()
    
    # 3. P/R/F1
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['val_precision'], 'g-', label='Precision')
    plt.plot(epochs, history['val_recall'], 'b-', label='Recall')
    plt.plot(epochs, history['val_f1'], 'r-', label='F1')
    plt.title('Metrics Evolution'); plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(save_dir, '02_metrics_evolution.png')); plt.close()
    
    # 4. Error vs Depth
    err = [1-x for x in history['val_acc']]
    plt.figure(figsize=(10, 6)); plt.plot(epochs, err, 'k-x'); plt.title('Error Rate vs Training Stage'); plt.ylabel('Error Rate')
    for ep, txt in config.UNFREEZE_SCHEDULE.items():
        if ep < len(epochs): plt.axvline(ep+1, color='r', ls='--'); plt.text(ep+1.1, max(err)*0.95, txt, color='r', rotation=90)
    plt.savefig(os.path.join(save_dir, '03_error_vs_depth.png')); plt.close()
    
    # 5. ROC Curves
    plt.figure(figsize=(12, 10))
    for i, cls in enumerate(classes):
        try:
            fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
            plt.plot(fpr, tpr, label=f'{cls} (AUC={roc_auc_score(y_true[:, i], y_pred[:, i]):.2f})')
        except: pass
    plt.plot([0,1],[0,1],'k--'); plt.legend(); plt.title('ROC Curves'); plt.savefig(os.path.join(save_dir, 'roc_curves.png')); plt.close()

def plot_visuals(model, loader, classes, save_dir):
    model.eval()
    try: i, t, l = next(iter(loader))
    except: return
    i, t = i.to(config.DEVICE), t.to(config.DEVICE)
    with torch.no_grad(): p = torch.sigmoid(model(i, t))
    p = (p > 0.5).int().cpu().numpy(); l = l.int().numpy(); i = i.cpu().permute(0,2,3,1).numpy()
    
    plt.figure(figsize=(12, 12))
    for k in range(min(9, len(i))):
        plt.subplot(3,3,k+1); plt.imshow(np.clip(i[k]*0.229+0.485, 0, 1))
        tr = [classes[j] for j,x in enumerate(l[k]) if x]; pr = [classes[j] for j,x in enumerate(p[k]) if x]
        c = 'green' if tr==pr else 'red'
        plt.title(f"T: {','.join(tr)}\nP: {','.join(pr)}", color=c, fontsize=8); plt.axis('off')
    plt.savefig(os.path.join(save_dir, '04_visual_predictions.png')); plt.close()

def monitor():
    try: print(f"[System] CPU: {psutil.cpu_percent()}% GPU Mem: {torch.cuda.memory_allocated(0)/1024**3:.2f}GB")
    except: pass

# ==========================================
# 6. Training
# ==========================================
class MedicalDataset(Dataset):
    def __init__(self, df, label_classes, tfm=None):
        self.df = df; self.lbl = label_classes; self.tfm = tfm
        self.tab = df[config.TABULAR_FEATURES].values.astype(np.float32)
        self.y = df[label_classes].values.astype(np.float32)
        self.imgs = df['image_index'].values
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        try: img = Image.open(os.path.join(config.IMAGE_DIR, self.imgs[idx])).convert('RGB')
        except: img = Image.new('RGB', (224, 224))
        if self.tfm: img = self.tfm(img)
        return img, torch.tensor(self.tab[idx]), torch.tensor(self.y[idx])

def train_hybrid(train_df, val_df, classes):
    print("STARTING HYBRID TRAINING")
    tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_ds = MedicalDataset(train_df, classes, transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]))
    val_ds = MedicalDataset(val_df, classes, tfm)
    
    sampler = create_balanced_sampler(train_df, classes) if config.USE_BALANCED_SAMPLER else None
    train_dl = DataLoader(train_ds, config.BATCH_SIZE, sampler=sampler, num_workers=0)
    val_dl = DataLoader(val_ds, config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = ImprovedHybridNet(len(classes), len(config.TABULAR_FEATURES)).to(config.DEVICE)
    opt = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=2, verbose=True)
    crit = FocalLoss(config.FOCAL_ALPHA, config.FOCAL_GAMMA) if config.USE_FOCAL_LOSS else nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()
    
    hist = {k:[] for k in ['train_loss', 'val_auc', 'val_acc', 'val_f1', 'val_precision', 'val_recall']}
    best_auc = 0
    
    for ep in range(config.NUM_EPOCHS):
        model.unfreeze(list(filter(None, [v if k==ep else None for k,v in config.UNFREEZE_SCHEDULE.items()]))) # Parse schedule
        
        model.train(); run_loss = 0
        pbar = tqdm(train_dl, desc=f"Epoch {ep+1}")
        for i, (im, tb, lb) in enumerate(pbar):
            im, tb, lb = im.to(config.DEVICE), tb.to(config.DEVICE), lb.to(config.DEVICE)
            with torch.cuda.amp.autocast():
                loss = crit(model(im, tb), lb) / config.ACCUMULATION_STEPS
            scaler.scale(loss).backward()
            if (i+1)%config.ACCUMULATION_STEPS==0: scaler.step(opt); scaler.update(); opt.zero_grad()
            run_loss += loss.item()*config.ACCUMULATION_STEPS
            pbar.set_postfix({'loss': loss.item()*config.ACCUMULATION_STEPS})
        
        hist['train_loss'].append(run_loss/len(train_dl))
        
        model.eval(); preds, targs = [], []
        with torch.no_grad():
            for im, tb, lb in val_dl:
                im, tb, lb = im.to(config.DEVICE), tb.to(config.DEVICE), lb.to(config.DEVICE)
                preds.append(torch.sigmoid(model(im, tb)).cpu().numpy()); targs.append(lb.cpu().numpy())
        
        y_p = np.vstack(preds); y_t = np.vstack(targs)
        auc = roc_auc_score(y_t, y_p, average='macro')
        acc = accuracy_score(y_t, (y_p>0.5).astype(int))
        f1 = f1_score(y_t, (y_p>0.5).astype(int), average='macro', zero_division=0)
        
        hist['val_auc'].append(auc); hist['val_acc'].append(acc)
        hist['val_f1'].append(f1); hist['val_precision'].append(precision_score(y_t, (y_p>0.5).astype(int), average='macro', zero_division=0))
        hist['val_recall'].append(recall_score(y_t, (y_p>0.5).astype(int), average='macro', zero_division=0))
        
        print(f"Ep {ep+1} | Loss: {hist['train_loss'][-1]:.4f} | AUC: {auc:.2%} | Acc: {acc:.2%}")
        sched.step(auc)
        
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, "best_hybrid_model.pth"))
            
    plot_all_metrics(hist, y_t, y_p, classes, config.OUTPUT_DIR)
    plot_visuals(model, DataLoader(val_ds, batch_size=9, shuffle=True), classes, config.OUTPUT_DIR)
    
    report = classification_report(y_t, (y_p>0.5).astype(int), target_names=classes, zero_division=0)
    print(report)
    with open(os.path.join(config.OUTPUT_DIR, "final_improved_report.txt"), "w") as f: f.write(report)

if __name__ == "__main__":
    monitor()
    tr, val, cls = load_and_preprocess_data()
    train_xgboost(tr, val, cls)
    train_hybrid(tr, val, cls)
