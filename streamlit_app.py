"""
Streamlit App for Medical X-Ray Disease Prediction
===================================================
This app provides a testing interface for the trained Hybrid Model.
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os

# ==========================================
# Model Definition (Must match training)
# ==========================================
class ImprovedHybridNet(nn.Module):
    def __init__(self, n_classes=15, n_tab=5):
        super().__init__()
        self.resnet = models.resnet50(pretrained=False)
        self.resnet.fc = nn.Identity()
        self.tab = nn.Sequential(
            nn.Linear(n_tab, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU()
        )
        self.clf = nn.Sequential(
            nn.Linear(2048+32, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_classes)
        )
        
    def forward(self, img, tab):
        x1 = self.resnet(img)
        x2 = self.tab(tab)
        return self.clf(torch.cat((x1, x2), 1))

# ==========================================
# Configuration
# ==========================================
MODEL_PATH = r"d:\Medicostream\model_outputs\best_hybrid_model.pth"
CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion',
    'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass',
    'No Finding', 'Nodule', 'Pleural_Thickening', 'Pneumonia', 'Pneumothorax'
]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Image Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# Load Model (Cached)
# ==========================================
@st.cache_resource
def load_model():
    model = ImprovedHybridNet(n_classes=15, n_tab=5)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model, True
    return None, False

# ==========================================
# Streamlit UI
# ==========================================
def main():
    st.set_page_config(
        page_title="X-Ray Disease Predictor",
        page_icon="🩺",
        layout="wide"
    )
    
    # Header
    st.title("🩺 Chest X-Ray Disease Prediction")
    st.markdown("**Hybrid Model (ResNet50 + Tabular MLP)** - Testing Interface")
    st.divider()
    
    # Load Model
    model, loaded = load_model()
    
    if not loaded:
        st.error(f"❌ Model file not found at: `{MODEL_PATH}`")
        st.info("Please ensure training has completed and `best_hybrid_model.pth` exists.")
        return
    
    st.success(f"✅ Model loaded successfully! Device: **{DEVICE.upper()}**")
    
    # Layout: Two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload X-Ray Image")
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image (PNG/JPG)",
            type=["png", "jpg", "jpeg"]
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded X-Ray", use_container_width=True)
    
    with col2:
        st.subheader("📋 Patient Information")
        
        age = st.slider("Patient Age", min_value=0, max_value=120, value=45)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        view = st.radio("View Position", ["PA (Posteroanterior)", "AP (Anteroposterior)"], horizontal=True)
        
        # Normalize age (approximate, using training mean/std)
        age_normalized = (age - 47) / 17  # Approximate normalization
        
        # Create tabular features
        gender_m = 1 if gender == "Male" else 0
        gender_f = 1 if gender == "Female" else 0
        view_pa = 1 if "PA" in view else 0
        view_ap = 1 if "AP" in view else 0
        
        tabular = torch.tensor([[age_normalized, view_pa, view_ap, gender_m, gender_f]], dtype=torch.float32)
    
    st.divider()
    
    # Predict Button
    if uploaded_file and st.button("🔍 Analyze X-Ray", type="primary", use_container_width=True):
        with st.spinner("Analyzing image..."):
            # Preprocess image
            img_tensor = transform(image).unsqueeze(0).to(DEVICE)
            tabular_tensor = tabular.to(DEVICE)
            
            # Inference
            with torch.no_grad():
                logits = model(img_tensor, tabular_tensor)
                probs = torch.sigmoid(logits).cpu().numpy()[0]
            
            # Results
            st.subheader("🩻 Prediction Results")
            
            # Sort by probability
            sorted_idx = np.argsort(probs)[::-1]
            
            # Display as cards
            cols = st.columns(3)
            for i, idx in enumerate(sorted_idx[:6]):  # Top 6
                with cols[i % 3]:
                    prob = probs[idx]
                    disease = CLASSES[idx]
                    
                    if prob > 0.5:
                        st.error(f"**{disease}**\n\n{prob:.1%}")
                    elif prob > 0.3:
                        st.warning(f"**{disease}**\n\n{prob:.1%}")
                    else:
                        st.info(f"**{disease}**\n\n{prob:.1%}")
            
            # Full Table
            st.divider()
            st.subheader("📊 All Predictions")
            
            results_data = {
                "Disease": [CLASSES[i] for i in sorted_idx],
                "Probability": [f"{probs[i]:.2%}" for i in sorted_idx],
                "Status": ["⚠️ Detected" if probs[i] > 0.5 else "✅ Normal" for i in sorted_idx]
            }
            st.dataframe(results_data, use_container_width=True)
            
            # Summary
            detected = [CLASSES[i] for i in range(len(CLASSES)) if probs[i] > 0.5]
            if detected:
                st.warning(f"**Findings Detected:** {', '.join(detected)}")
            else:
                st.success("**No significant findings detected.**")
    
    # Footer
    st.divider()
    st.caption("⚠️ **Disclaimer**: This is a research tool and should not be used for clinical diagnosis.")

if __name__ == "__main__":
    main()
