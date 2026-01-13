import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import warnings
from collections import Counter
import os
warnings.filterwarnings('ignore')

# ============================================================================
# COMPREHENSIVE EXPLORATORY DATA ANALYSIS (EDA)
# Medical Imaging Dataset
# ============================================================================

def perform_comprehensive_eda(csv_path, output_folder='eda_on_csv_outputs', image_folder=None):
    """
    Perform comprehensive exploratory data analysis on medical imaging dataset.
    
    Parameters:
    -----------
    csv_path : str
        Path to the synchronized CSV file
    output_folder : str
        Folder to save EDA outputs
    image_folder : str, optional
        Path to folder containing image files (for image-based analysis)
    """
    
    # Create output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    print(f"\n{'#'*80}")
    print(f"# COMPREHENSIVE EXPLORATORY DATA ANALYSIS")
    print(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*80}\n")
    
    # ========================================================================
    # LOAD DATA
    # ========================================================================
    print("="*80)
    print("LOADING DATA")
    print("="*80)
    
    df = pd.read_csv(csv_path)
    print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    
    # ========================================================================
    # SECTION 1: DATASET OVERVIEW
    # ========================================================================
    print("="*80)
    print("SECTION 1: DATASET OVERVIEW")
    print("="*80 + "\n")
    
    print("Dataset Shape:", df.shape)
    print(f"Total Records: {df.shape[0]:,}")
    print(f"Total Features: {df.shape[1]}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n")
    
    print("Column Names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:>2}. {col}")
    
    print("\n" + "-"*80)
    print("Data Types:")
    print("-"*80)
    print(df.dtypes)
    
    print("\n" + "-"*80)
    print("Missing Values:")
    print("-"*80)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✓ No missing values detected")
    else:
        print(missing[missing > 0])
    
    # ========================================================================
    # SECTION 2: STATISTICAL SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 2: STATISTICAL SUMMARY")
    print("="*80 + "\n")
    
    # Numerical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"Numerical Features: {len(numeric_cols)}")
    
    if numeric_cols:
        print("\nDescriptive Statistics:")
        print(df[numeric_cols].describe().T)
        
        # Additional statistics
        print("\n" + "-"*80)
        print("Additional Statistics:")
        print("-"*80)
        
        stats_df = pd.DataFrame({
            'Feature': numeric_cols,
            'Mean': df[numeric_cols].mean(),
            'Median': df[numeric_cols].median(),
            'Std Dev': df[numeric_cols].std(),
            'Min': df[numeric_cols].min(),
            'Max': df[numeric_cols].max(),
            'Range': df[numeric_cols].max() - df[numeric_cols].min(),
            'Skewness': df[numeric_cols].skew(),
            'Kurtosis': df[numeric_cols].kurtosis()
        })
        
        print(stats_df.to_string(index=False))
    
    # Categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"\n\nCategorical Features: {len(categorical_cols)}")
    
    if categorical_cols:
        print("\nCategorical Feature Summary:")
        for col in categorical_cols:
            unique_count = df[col].nunique()
            print(f"\n  {col}:")
            print(f"    Unique values: {unique_count}")
            if unique_count <= 10:
                value_counts = df[col].value_counts()
                for val, count in value_counts.items():
                    pct = (count / len(df)) * 100
                    print(f"      {val}: {count:,} ({pct:.1f}%)")
    
    # ========================================================================
    # SECTION 3: GENDER ANALYSIS (if applicable)
    # ========================================================================
    if 'gender' in df.columns:
        print("\n" + "="*80)
        print("SECTION 3: GENDER DISTRIBUTION ANALYSIS")
        print("="*80 + "\n")
        
        gender_counts = df['gender'].value_counts()
        print("Gender Distribution:")
        for gender, count in gender_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {gender}: {count:,} ({pct:.1f}%)")
        
        # Gender ratio
        if 'M' in gender_counts.index and 'F' in gender_counts.index:
            ratio = gender_counts['M'] / gender_counts['F']
            print(f"\nMale to Female Ratio: {ratio:.2f}:1")
    
    # ========================================================================
    # SECTION 4: AGE ANALYSIS (if applicable)
    # ========================================================================
    if 'patient_age' in df.columns:
        print("\n" + "="*80)
        print("SECTION 4: AGE DISTRIBUTION ANALYSIS")
        print("="*80 + "\n")
        
        print("Age Statistics:")
        print(f"  Minimum Age: {df['patient_age'].min()}")
        print(f"  Maximum Age: {df['patient_age'].max()}")
        print(f"  Mean Age: {df['patient_age'].mean():.1f}")
        print(f"  Median Age: {df['patient_age'].median():.0f}")
        print(f"  Std Dev: {df['patient_age'].std():.1f}")
        print(f"  Range: {df['patient_age'].max() - df['patient_age'].min()}")
        
        # Age groups
        age_bins = [0, 18, 30, 45, 60, 75, 120]
        age_labels = ['0-18', '19-30', '31-45', '46-60', '61-75', '76+']
        df['age_group'] = pd.cut(df['patient_age'], bins=age_bins, labels=age_labels)
        
        print("\nAge Group Distribution:")
        age_group_counts = df['age_group'].value_counts().sort_index()
        for group, count in age_group_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {group}: {count:,} ({pct:.1f}%)")
    
    # ========================================================================
    # SECTION 5: CORRELATION ANALYSIS
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 5: CORRELATION ANALYSIS")
    print("="*80 + "\n")
    
    correlation_matrix = None
    if len(numeric_cols) > 1:
        correlation_matrix = df[numeric_cols].corr()
        
        print("Correlation Matrix:")
        print(correlation_matrix)
        
        # Find strong correlations
        print("\n" + "-"*80)
        print("Strong Correlations (|r| > 0.7):")
        print("-"*80)
        
        strong_corr = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    strong_corr.append({
                        'Feature 1': correlation_matrix.columns[i],
                        'Feature 2': correlation_matrix.columns[j],
                        'Correlation': corr_value
                    })
        
        if strong_corr:
            for item in strong_corr:
                print(f"  {item['Feature 1']} <-> {item['Feature 2']}: {item['Correlation']:.3f}")
        else:
            print("  No strong correlations found")
        
        # Moderate correlations
        print("\n" + "-"*80)
        print("Moderate Correlations (0.5 < |r| ≤ 0.7):")
        print("-"*80)
        
        moderate_corr = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if 0.5 < abs(corr_value) <= 0.7:
                    moderate_corr.append({
                        'Feature 1': correlation_matrix.columns[i],
                        'Feature 2': correlation_matrix.columns[j],
                        'Correlation': corr_value
                    })
        
        if moderate_corr:
            for item in moderate_corr:
                print(f"  {item['Feature 1']} <-> {item['Feature 2']}: {item['Correlation']:.3f}")
        else:
            print("  No moderate correlations found")
    
    # ========================================================================
    # SECTION 6: VISUALIZATIONS (STANDARD)
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 6: GENERATING VISUALIZATIONS")
    print("="*80 + "\n")
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # 6.1: Distribution plots for numerical features
    if numeric_cols:
        print("Creating distribution plots...")
        
        n_features = len(numeric_cols)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            
            # Histogram with KDE
            ax.hist(df[col].dropna(), bins=30, alpha=0.7, color='skyblue', 
                   edgecolor='black', density=True, label='Histogram')
            
            # Add KDE
            try:
                df[col].dropna().plot(kind='kde', ax=ax, color='red', 
                                     linewidth=2, label='KDE')
            except:
                pass
            
            # Add mean line
            mean_val = df[col].mean()
            ax.axvline(mean_val, color='green', linestyle='--', 
                      linewidth=2, label=f'Mean: {mean_val:.2f}')
            
            # Add median line
            median_val = df[col].median()
            ax.axvline(median_val, color='orange', linestyle=':', 
                      linewidth=2, label=f'Median: {median_val:.2f}')
            
            ax.set_xlabel(col, fontsize=10)
            ax.set_ylabel('Density', fontsize=10)
            ax.set_title(f'Distribution: {col}', fontsize=12, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/01_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 01_distributions.png")
    
    # 6.2: Box plots for numerical features
    if numeric_cols:
        print("Creating box plots...")
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            
            data = df[col].dropna()
            bp = ax.boxplot([data], labels=[col], patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(linewidth=1.5),
                           capprops=dict(linewidth=1.5))
            
            ax.set_ylabel('Value', fontsize=10)
            ax.set_title(f'Box Plot: {col}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add statistics text
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            ax.text(0.02, 0.98, f'Q1: {q1:.2f}\nMedian: {data.median():.2f}\nQ3: {q3:.2f}\nIQR: {iqr:.2f}',
                   transform=ax.transAxes, fontsize=8, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Hide empty subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/02_boxplots.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 02_boxplots.png")
    
    # 6.3: Correlation heatmap
    if len(numeric_cols) > 1:
        print("Creating correlation heatmap...")
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   mask=mask, ax=ax, vmin=-1, vmax=1)
        
        ax.set_title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{output_folder}/03_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 03_correlation_heatmap.png")
    
    # 6.4: Gender distribution (if applicable)
    if 'gender' in df.columns:
        print("Creating gender distribution plots...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Pie chart
        gender_counts = df['gender'].value_counts()
        colors = ['#3498db', '#e74c3c', '#95a5a6']
        axes[0].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
                   startangle=90, colors=colors[:len(gender_counts)], 
                   explode=[0.05]*len(gender_counts))
        axes[0].set_title('Gender Distribution (Pie Chart)', fontsize=14, fontweight='bold')
        
        # Bar chart
        axes[1].bar(gender_counts.index, gender_counts.values, 
                   color=colors[:len(gender_counts)], alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Gender', fontsize=12)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('Gender Distribution (Bar Chart)', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (gender, count) in enumerate(gender_counts.items()):
            axes[1].text(i, count, f'{count:,}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/04_gender_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 04_gender_distribution.png")
    
    # 6.5: Age distribution (if applicable)
    if 'patient_age' in df.columns:
        print("Creating age distribution plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Histogram
        axes[0, 0].hist(df['patient_age'], bins=30, alpha=0.7, color='teal', 
                       edgecolor='black')
        axes[0, 0].axvline(df['patient_age'].mean(), color='red', linestyle='--', 
                          linewidth=2, label=f"Mean: {df['patient_age'].mean():.1f}")
        axes[0, 0].axvline(df['patient_age'].median(), color='orange', linestyle=':', 
                          linewidth=2, label=f"Median: {df['patient_age'].median():.0f}")
        axes[0, 0].set_xlabel('Age', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].set_title('Age Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Box plot
        axes[0, 1].boxplot([df['patient_age']], labels=['Age'], patch_artist=True,
                          boxprops=dict(facecolor='lightgreen', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2))
        axes[0, 1].set_ylabel('Age', fontsize=12)
        axes[0, 1].set_title('Age Box Plot', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Age group distribution
        if 'age_group' in df.columns:
            age_group_counts = df['age_group'].value_counts().sort_index()
            axes[1, 0].bar(range(len(age_group_counts)), age_group_counts.values,
                          tick_label=age_group_counts.index, alpha=0.7, 
                          color='coral', edgecolor='black')
            axes[1, 0].set_xlabel('Age Group', fontsize=12)
            axes[1, 0].set_ylabel('Count', fontsize=12)
            axes[1, 0].set_title('Distribution by Age Group', fontsize=14, fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
            plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # Add value labels
            for i, count in enumerate(age_group_counts.values):
                axes[1, 0].text(i, count, f'{count:,}', ha='center', va='bottom')
        
        # Q-Q plot
        stats.probplot(df['patient_age'], dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/05_age_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 05_age_analysis.png")
    
    # 6.6: Gender vs Age analysis (if both available)
    if 'gender' in df.columns and 'patient_age' in df.columns:
        print("Creating gender-age analysis...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Box plot by gender
        gender_groups = [df[df['gender'] == g]['patient_age'].dropna() 
                        for g in df['gender'].unique()]
        bp = axes[0].boxplot(gender_groups, labels=df['gender'].unique(),
                            patch_artist=True)
        
        # Color boxes
        colors = ['lightblue', 'lightpink', 'lightgray']
        for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
            patch.set_facecolor(color)
        
        axes[0].set_xlabel('Gender', fontsize=12)
        axes[0].set_ylabel('Age', fontsize=12)
        axes[0].set_title('Age Distribution by Gender', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Violin plot by gender
        gender_age_data = df[['gender', 'patient_age']].dropna()
        for i, gender in enumerate(df['gender'].unique()):
            data = gender_age_data[gender_age_data['gender'] == gender]['patient_age']
            parts = axes[1].violinplot([data], positions=[i], widths=0.7,
                                      showmeans=True, showmedians=True)
            for pc in parts['bodies']:
                pc.set_facecolor(colors[i])
                pc.set_alpha(0.7)
        
        axes[1].set_xticks(range(len(df['gender'].unique())))
        axes[1].set_xticklabels(df['gender'].unique())
        axes[1].set_xlabel('Gender', fontsize=12)
        axes[1].set_ylabel('Age', fontsize=12)
        axes[1].set_title('Age Distribution by Gender (Violin Plot)', 
                         fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/06_gender_age_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 06_gender_age_analysis.png")
    
    # ========================================================================
    # SECTION 7: MEDICAL IMAGING SPECIFIC ANALYSIS
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 7: MEDICAL IMAGING ANALYSIS")
    print("="*80 + "\n")
    
    if 'finding_labels' in df.columns:
        # 7.1: Normal vs Abnormal Distribution (Pie Chart)
        print("Creating Normal vs Abnormal distribution plot...")
        df['is_normal'] = df['finding_labels'].apply(lambda x: 1 if x == 'No Finding' else 0)
        df['case_type'] = df['is_normal'].apply(lambda x: 'Normal' if x == 1 else 'Abnormal')
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        case_counts = df['case_type'].value_counts()
        colors_case = ['#2ecc71', '#e74c3c']  # Green for normal, Red for abnormal
        
        # Pie chart
        explode = (0.05, 0.05) if len(case_counts) == 2 else None
        wedges, texts, autotexts = axes[0].pie(case_counts, labels=case_counts.index, 
                                               autopct='%1.1f%%', colors=colors_case, 
                                               startangle=90, explode=explode, shadow=True,
                                               textprops={'fontsize': 12})
        for autotext in autotexts:
            autotext.set_fontweight('bold')
        axes[0].set_title('Distribution of Normal vs Abnormal Cases', fontsize=14, fontweight='bold')
        
        # Bar chart with counts
        bars = axes[1].bar(case_counts.index, case_counts.values, color=colors_case, 
                          alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[1].set_xlabel('Case Type', fontsize=12)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('Normal vs Abnormal Case Counts', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, count in zip(bars, case_counts.values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                        f'{count:,}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/07_normal_vs_abnormal.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 07_normal_vs_abnormal.png")
        
        # Print statistics
        print(f"\n  Normal vs Abnormal Statistics:")
        for case_type, count in case_counts.items():
            pct = (count / len(df)) * 100
            print(f"    {case_type}: {count:,} ({pct:.1f}%)")
        
        # 7.2: Frequency of Each Disease Label (Bar Chart for Multi-label Data)
        print("\nCreating Disease Frequency plot...")
        all_labels = []
        for labels in df['finding_labels']:
            if pd.notna(labels):
                all_labels.extend(labels.split('|'))
        
        label_counts = Counter(all_labels)
        labels_df = pd.DataFrame.from_dict(label_counts, orient='index', 
                                           columns=['Count']).sort_values('Count', ascending=False)
        
        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(14, max(10, len(labels_df) * 0.4)))
        colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels_df)))
        
        bars = ax.barh(range(len(labels_df)), labels_df['Count'], color=colors_bar, 
                      alpha=0.8, edgecolor='black')
        ax.set_yticks(range(len(labels_df)))
        ax.set_yticklabels(labels_df.index, fontsize=10)
        ax.set_xlabel('Count', fontsize=12)
        ax.set_ylabel('Diagnostic Label', fontsize=12)
        ax.set_title('Frequency of Diagnostic Labels (Multi-label)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()  # Highest count at top
        
        # Add value labels on bars
        for i, (bar, count) in enumerate(zip(bars, labels_df['Count'])):
            ax.text(bar.get_width() + max(labels_df['Count']) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{count:,}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/08_disease_frequency.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 08_disease_frequency.png")
        
        # Print top diagnoses
        print(f"\n  Top 10 Diagnostic Labels:")
        for label, count in list(label_counts.most_common(10)):
            pct = (count / len(df)) * 100
            print(f"    {label}: {count:,} ({pct:.1f}%)")
        
        # 7.3: Proportion of Patients with Multiple Diagnoses (Comorbidity Analysis)
        print("\nCreating Multiple Diagnoses (Comorbidity) analysis...")
        df['num_conditions'] = df['finding_labels'].apply(
            lambda x: len(x.split('|')) if x != 'No Finding' else 0
        )
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Distribution of number of conditions (all cases)
        condition_counts_all = df['num_conditions'].value_counts().sort_index()
        colors_cond = plt.cm.coolwarm(np.linspace(0, 1, len(condition_counts_all)))
        
        axes[0].bar(condition_counts_all.index, condition_counts_all.values, 
                   color=colors_cond, alpha=0.8, edgecolor='black')
        axes[0].set_xlabel('Number of Conditions per Image', fontsize=12)
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Distribution of Conditions per Image (All Cases)', 
                         fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, count in enumerate(condition_counts_all.values):
            axes[0].text(condition_counts_all.index[i], count, f'{count:,}', 
                        ha='center', va='bottom', fontsize=9)
        
        # Filter for abnormal cases only (comorbidity focus)
        abnormal_cases = df[df['case_type'] == 'Abnormal']
        if len(abnormal_cases) > 0:
            condition_counts_abnormal = abnormal_cases['num_conditions'].value_counts().sort_index()
            colors_abnormal = plt.cm.Reds(np.linspace(0.3, 0.9, len(condition_counts_abnormal)))
            
            axes[1].bar(condition_counts_abnormal.index, condition_counts_abnormal.values,
                       color=colors_abnormal, alpha=0.8, edgecolor='black')
            axes[1].set_xlabel('Number of Conditions per Image', fontsize=12)
            axes[1].set_ylabel('Count', fontsize=12)
            axes[1].set_title('Comorbidities in Abnormal Cases', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for i, count in enumerate(condition_counts_abnormal.values):
                axes[1].text(condition_counts_abnormal.index[i], count, f'{count:,}',
                            ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/09_comorbidities.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 09_comorbidities.png")
        
        # Print comorbidity statistics
        print(f"\n  Comorbidity Statistics:")
        print(f"    Images with 0 conditions (Normal): {(df['num_conditions'] == 0).sum():,}")
        print(f"    Images with 1 condition: {(df['num_conditions'] == 1).sum():,}")
        print(f"    Images with 2+ conditions: {(df['num_conditions'] >= 2).sum():,}")
        print(f"    Max conditions in single image: {df['num_conditions'].max()}")
        
        # 7.4: Correlation Between Diagnostic Labels (Heatmap for Multi-label Data)
        print("\nCreating Label Correlation Heatmap...")
        unique_diseases = sorted([l for l in label_counts.keys() if l != 'No Finding'])
        
        if len(unique_diseases) >= 2:
            # Create binary matrix for each disease
            binary_matrix = pd.DataFrame(0, index=df.index, columns=unique_diseases)
            for idx, row in df.iterrows():
                if pd.notna(row['finding_labels']):
                    curr_labels = row['finding_labels'].split('|')
                    for label in curr_labels:
                        if label in unique_diseases:
                            binary_matrix.at[idx, label] = 1
            
            # Compute correlation between diseases
            label_corr = binary_matrix.corr()
            
            fig, ax = plt.subplots(figsize=(max(12, len(unique_diseases)), 
                                            max(10, len(unique_diseases) * 0.8)))
            mask = np.triu(np.ones_like(label_corr, dtype=bool))
            sns.heatmap(label_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, 
                       mask=mask, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
                       annot_kws={"size": 8}, vmin=-1, vmax=1)
            ax.set_title('Correlation Between Diagnostic Labels (Comorbidity Pattern)', 
                        fontsize=14, fontweight='bold')
            plt.xticks(rotation=45, ha='right', fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/10_label_correlation.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved: 10_label_correlation.png")
            
            # Find and print strong label correlations
            print(f"\n  Strong Label Correlations (|r| > 0.3):")
            strong_label_corr = []
            for i in range(len(label_corr.columns)):
                for j in range(i+1, len(label_corr.columns)):
                    corr_val = label_corr.iloc[i, j]
                    if abs(corr_val) > 0.3:
                        strong_label_corr.append({
                            'Label 1': label_corr.columns[i],
                            'Label 2': label_corr.columns[j],
                            'Correlation': corr_val
                        })
            
            if strong_label_corr:
                strong_label_corr.sort(key=lambda x: abs(x['Correlation']), reverse=True)
                for item in strong_label_corr[:10]:
                    print(f"    {item['Label 1']} <-> {item['Label 2']}: {item['Correlation']:.3f}")
            else:
                print("    No strong label correlations found")
        else:
            print("  ⚠ Not enough unique diseases to compute label correlation")
    else:
        print("  ⚠ 'finding_labels' column not found, skipping medical imaging analysis")
    
    # ========================================================================
    # SECTION 8: PATIENT-LEVEL ANALYSIS
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 8: PATIENT-LEVEL ANALYSIS")
    print("="*80 + "\n")
    
    if 'patient_id' in df.columns:
        print("Creating Patient-Level Repetition analysis...")
        images_per_patient = df['patient_id'].value_counts()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 8.1: Histogram of images per patient (log scale)
        axes[0, 0].hist(images_per_patient, bins=50, color='purple', alpha=0.7, 
                       edgecolor='black', log=True)
        axes[0, 0].set_xlabel('Number of Images per Patient', fontsize=12)
        axes[0, 0].set_ylabel('Number of Patients (Log Scale)', fontsize=12)
        axes[0, 0].set_title('Distribution of Images per Patient', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axvline(images_per_patient.mean(), color='red', linestyle='--', 
                          label=f'Mean: {images_per_patient.mean():.1f}')
        axes[0, 0].axvline(images_per_patient.median(), color='orange', linestyle=':', 
                          label=f'Median: {images_per_patient.median():.0f}')
        axes[0, 0].legend()
        
        # 8.2: Top patients with most images
        top_n = min(15, len(images_per_patient))
        top_patients = images_per_patient.head(top_n)
        colors_patients = plt.cm.plasma(np.linspace(0.2, 0.8, top_n))
        
        axes[0, 1].barh(range(top_n), top_patients.values, color=colors_patients, 
                       alpha=0.8, edgecolor='black')
        axes[0, 1].set_yticks(range(top_n))
        axes[0, 1].set_yticklabels([f'Patient {pid}' for pid in top_patients.index], fontsize=9)
        axes[0, 1].set_xlabel('Number of Images', fontsize=12)
        axes[0, 1].set_title(f'Top {top_n} Patients by Image Count', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        axes[0, 1].invert_yaxis()
        
        # Add value labels
        for i, count in enumerate(top_patients.values):
            axes[0, 1].text(count + max(top_patients.values) * 0.01, i, f'{count}', 
                           va='center', fontsize=9)
        
        # 8.3: Distribution of patient repetition categories
        repeat_categories = pd.cut(images_per_patient, bins=[0, 1, 5, 10, 50, float('inf')],
                                   labels=['1 image', '2-5 images', '6-10 images', 
                                          '11-50 images', '50+ images'])
        repeat_counts = repeat_categories.value_counts().sort_index()
        
        colors_repeat = plt.cm.viridis(np.linspace(0.2, 0.8, len(repeat_counts)))
        wedges, texts, autotexts = axes[1, 0].pie(repeat_counts, labels=repeat_counts.index,
                                                   autopct='%1.1f%%', colors=colors_repeat,
                                                   startangle=90, explode=[0.02]*len(repeat_counts))
        axes[1, 0].set_title('Patient Repetition Categories', fontsize=14, fontweight='bold')
        
        # 8.4: Box plot of images per patient
        axes[1, 1].boxplot([images_per_patient], labels=['Images per Patient'], 
                          patch_artist=True, boxprops=dict(facecolor='lightcoral', alpha=0.7),
                          medianprops=dict(color='darkred', linewidth=2))
        axes[1, 1].set_ylabel('Number of Images', fontsize=12)
        axes[1, 1].set_title('Images per Patient Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # Add statistics text
        q1 = images_per_patient.quantile(0.25)
        q3 = images_per_patient.quantile(0.75)
        axes[1, 1].text(0.02, 0.98, 
                       f'Patients: {len(images_per_patient):,}\n'
                       f'Min: {images_per_patient.min()}\n'
                       f'Max: {images_per_patient.max()}\n'
                       f'Mean: {images_per_patient.mean():.1f}\n'
                       f'Median: {images_per_patient.median():.0f}',
                       transform=axes[1, 1].transAxes, fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/11_patient_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 11_patient_analysis.png")
        
        # Print patient-level statistics
        print(f"\n  Patient-Level Statistics:")
        print(f"    Total unique patients: {len(images_per_patient):,}")
        print(f"    Total images: {images_per_patient.sum():,}")
        print(f"    Average images per patient: {images_per_patient.mean():.2f}")
        print(f"    Median images per patient: {images_per_patient.median():.0f}")
        print(f"    Max images for single patient: {images_per_patient.max()}")
        print(f"    Patients with single image: {(images_per_patient == 1).sum():,}")
        print(f"    Patients with multiple images: {(images_per_patient > 1).sum():,}")
    else:
        print("  ⚠ 'patient_id' column not found, skipping patient-level analysis")
    
    # ========================================================================
    # SECTION 9: IMAGE-BASED ANALYSIS (Optional - requires image folder)
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 9: IMAGE-BASED ANALYSIS")
    print("="*80 + "\n")
    
    if image_folder and os.path.exists(image_folder) and 'image_index' in df.columns and 'finding_labels' in df.columns:
        try:
            import matplotlib.image as mpimg
            
            # Get all labels and find images for each
            all_labels_list = []
            for labels in df['finding_labels']:
                if pd.notna(labels):
                    all_labels_list.extend(labels.split('|'))
            label_counts_img = Counter(all_labels_list)
            
            # Get single-label images for cleaner samples
            single_label_df = df[df['finding_labels'].apply(lambda x: '|' not in str(x))]
            
            # Select top findings for visualization
            top_findings = single_label_df['finding_labels'].value_counts().head(9).index.tolist()
            
            # 9.1: Sample Radiography Images per Diagnostic Group
            print("Creating sample radiography images grid...")
            fig, axes = plt.subplots(3, 3, figsize=(15, 15))
            axes = axes.flatten()
            
            images_loaded = 0
            for i, finding in enumerate(top_findings):
                if i >= 9:
                    break
                
                # Get random image for this finding
                sample_rows = single_label_df[single_label_df['finding_labels'] == finding]
                if len(sample_rows) > 0:
                    sample_row = sample_rows.sample(1)
                    img_name = sample_row['image_index'].values[0]
                    img_path = os.path.join(image_folder, img_name)
                    
                    try:
                        img = mpimg.imread(img_path)
                        axes[i].imshow(img, cmap='gray')
                        # Truncate long finding names
                        display_name = finding[:25] + '...' if len(finding) > 25 else finding
                        axes[i].set_title(f"{display_name}\n({img_name})", fontsize=10, fontweight='bold')
                        axes[i].axis('off')
                        images_loaded += 1
                    except Exception as e:
                        axes[i].text(0.5, 0.5, f"Image Not Found\n{img_name}", 
                                    ha='center', va='center', fontsize=9)
                        axes[i].set_title(finding, fontsize=10)
                        axes[i].axis('off')
                else:
                    axes[i].text(0.5, 0.5, "No samples", ha='center', va='center')
                    axes[i].axis('off')
            
            # Hide unused axes
            for i in range(len(top_findings), 9):
                axes[i].set_visible(False)
            
            plt.suptitle('Sample Radiography Images per Diagnostic Group', 
                        fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/12_sample_images.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved: 12_sample_images.png ({images_loaded} images loaded)")
            
            # 9.2: Aggregate Image Statistics (Average Intensity per Class)
            print("\nCalculating aggregate image statistics (average intensity per class)...")
            intensity_stats = {}
            
            for finding in top_findings:
                # Sample up to 30 images per class to save time
                sample_imgs = single_label_df[single_label_df['finding_labels'] == finding]
                sample_imgs = sample_imgs.sample(min(30, len(sample_imgs)))
                intensities = []
                
                for img_name in sample_imgs['image_index']:
                    try:
                        img_path = os.path.join(image_folder, img_name)
                        img = mpimg.imread(img_path)
                        # Compute mean intensity (normalize to 0-1 if needed)
                        if img.max() > 1:
                            img = img / 255.0
                        intensities.append(np.mean(img))
                    except:
                        continue
                
                if intensities:
                    intensity_stats[finding] = {
                        'mean': np.mean(intensities),
                        'std': np.std(intensities),
                        'n_samples': len(intensities)
                    }
            
            if intensity_stats:
                fig, axes = plt.subplots(1, 2, figsize=(16, 7))
                
                # Bar chart of mean intensities
                labels_sorted = sorted(intensity_stats.keys(), 
                                       key=lambda x: intensity_stats[x]['mean'], reverse=True)
                means = [intensity_stats[l]['mean'] for l in labels_sorted]
                stds = [intensity_stats[l]['std'] for l in labels_sorted]
                
                colors_int = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(labels_sorted)))
                bars = axes[0].barh(range(len(labels_sorted)), means, xerr=stds,
                                   color=colors_int, alpha=0.8, edgecolor='black', capsize=3)
                axes[0].set_yticks(range(len(labels_sorted)))
                # Truncate labels for display
                display_labels = [l[:20] + '...' if len(l) > 20 else l for l in labels_sorted]
                axes[0].set_yticklabels(display_labels, fontsize=9)
                axes[0].set_xlabel('Mean Pixel Intensity (0-1)', fontsize=12)
                axes[0].set_title('Average Image Intensity by Diagnosis', fontsize=14, fontweight='bold')
                axes[0].grid(True, alpha=0.3, axis='x')
                axes[0].invert_yaxis()
                
                # Box plot comparison
                intensity_data = []
                intensity_labels = []
                for finding in labels_sorted:
                    sample_imgs = single_label_df[single_label_df['finding_labels'] == finding].sample(
                        min(30, len(single_label_df[single_label_df['finding_labels'] == finding])))
                    for img_name in sample_imgs['image_index']:
                        try:
                            img_path = os.path.join(image_folder, img_name)
                            img = mpimg.imread(img_path)
                            if img.max() > 1:
                                img = img / 255.0
                            intensity_data.append(np.mean(img))
                            intensity_labels.append(finding[:15] if len(finding) > 15 else finding)
                        except:
                            continue
                
                if intensity_data:
                    intensity_df = pd.DataFrame({'Intensity': intensity_data, 'Diagnosis': intensity_labels})
                    sns.boxplot(data=intensity_df, x='Diagnosis', y='Intensity', ax=axes[1], palette='coolwarm')
                    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right', fontsize=8)
                    axes[1].set_ylabel('Mean Pixel Intensity', fontsize=12)
                    axes[1].set_xlabel('Diagnosis', fontsize=12)
                    axes[1].set_title('Intensity Distribution by Diagnosis', fontsize=14, fontweight='bold')
                    axes[1].grid(True, alpha=0.3, axis='y')
                
                plt.tight_layout()
                plt.savefig(f'{output_folder}/13_avg_intensity.png', dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved: 13_avg_intensity.png")
                
                # Print intensity statistics
                print(f"\n  Average Intensity by Diagnosis (sampled):")
                for label in labels_sorted:
                    stats_info = intensity_stats[label]
                    print(f"    {label}: {stats_info['mean']:.4f} ± {stats_info['std']:.4f} (n={stats_info['n_samples']})")
            else:
                print("  ⚠ Could not compute intensity statistics")
                
        except ImportError:
            print("  ⚠ matplotlib.image not available, skipping image-based analysis")
        except Exception as e:
            print(f"  ⚠ Image analysis error: {str(e)}")
    else:
        if not image_folder:
            print("  ℹ Image folder not provided, skipping image-based analysis")
            print("    To enable: pass image_folder parameter to perform_comprehensive_eda()")
        elif not os.path.exists(image_folder):
            print(f"  ⚠ Image folder not found: {image_folder}")
        else:
            print("  ⚠ Required columns not found for image analysis")
    
    # ========================================================================
    # SECTION 10: GENERATE EDA REPORT
    # ========================================================================
    print("\n" + "="*80)
    print("SECTION 10: GENERATING EDA REPORT")
    print("="*80 + "\n")
    
    generate_eda_report(df, numeric_cols, categorical_cols, 
                       correlation_matrix if len(numeric_cols) > 1 else None,
                       f'{output_folder}/eda_report.txt',
                       f'{output_folder}/eda_report.md')
    
    print(f"  ✓ Saved: eda_report.txt")
    print(f"  ✓ Saved: eda_report.md")
    
    print("\n" + "="*80)
    print("✅ EDA COMPLETED SUCCESSFULLY")
    print(f"All outputs saved in: {output_folder}/")
    print("="*80 + "\n")
    
    return df


def generate_eda_report(df, numeric_cols, categorical_cols, correlation_matrix, 
                       txt_file, md_file):
    """Generate comprehensive EDA reports in text and markdown formats."""
    
    # Text report
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write(" "*20 + "EXPLORATORY DATA ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Dataset overview
        f.write("="*80 + "\n")
        f.write("1. DATASET OVERVIEW\n")
        f.write("="*80 + "\n\n")
        f.write(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
        f.write(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
        
        # Statistics
        f.write("="*80 + "\n")
        f.write("2. STATISTICAL SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        if numeric_cols:
            f.write("Numerical Features:\n")
            f.write(df[numeric_cols].describe().to_string())
            f.write("\n\n")
        
        # Correlations
        if correlation_matrix is not None:
            f.write("="*80 + "\n")
            f.write("3. CORRELATION ANALYSIS\n")
            f.write("="*80 + "\n\n")
            f.write(correlation_matrix.to_string())
            f.write("\n\n")
        
        # Medical Data Insights
        if 'finding_labels' in df.columns:
            f.write("="*80 + "\n")
            f.write("4. MEDICAL DATA INSIGHTS\n")
            f.write("="*80 + "\n\n")
            
            # Normal vs Abnormal
            if 'case_type' in df.columns:
                f.write("Normal vs Abnormal:\n")
                case_counts = df['case_type'].value_counts()
                for case_type, count in case_counts.items():
                    pct = (count / len(df)) * 100
                    f.write(f"  {case_type}: {count:,} ({pct:.1f}%)\n")
                f.write("\n")
            
            # Top diagnoses
            f.write("Top 10 Diagnoses:\n")
            all_labels = [label for sublist in df['finding_labels'].str.split('|') for label in sublist]
            for label, count in Counter(all_labels).most_common(10):
                f.write(f"  - {label}: {count:,}\n")
            f.write("\n")
            
            # Comorbidity stats
            if 'num_conditions' in df.columns:
                f.write("Comorbidity Statistics:\n")
                f.write(f"  Images with 0 conditions: {(df['num_conditions'] == 0).sum():,}\n")
                f.write(f"  Images with 1 condition: {(df['num_conditions'] == 1).sum():,}\n")
                f.write(f"  Images with 2+ conditions: {(df['num_conditions'] >= 2).sum():,}\n")
                f.write(f"  Max conditions: {df['num_conditions'].max()}\n")
        
        # Patient-level stats
        if 'patient_id' in df.columns:
            f.write("\n" + "="*80 + "\n")
            f.write("5. PATIENT-LEVEL STATISTICS\n")
            f.write("="*80 + "\n\n")
            images_per_patient = df['patient_id'].value_counts()
            f.write(f"Total unique patients: {len(images_per_patient):,}\n")
            f.write(f"Average images per patient: {images_per_patient.mean():.2f}\n")
            f.write(f"Max images per patient: {images_per_patient.max()}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    # Markdown report
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Exploratory Data Analysis Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        f.write("## 1. Dataset Overview\n\n")
        f.write(f"- **Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns\n")
        f.write(f"- **Memory Usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
        
        f.write("---\n\n")
        f.write("## 2. Statistical Summary\n\n")
        
        if numeric_cols:
            f.write("```\n")
            f.write(df[numeric_cols].describe().to_string())
            f.write("\n```\n\n")
        
        if correlation_matrix is not None:
            f.write("---\n\n")
            f.write("## 3. Correlation Matrix\n\n")
            f.write("```\n")
            f.write(correlation_matrix.to_string())
            f.write("\n```\n\n")
        
        if 'finding_labels' in df.columns:
            f.write("---\n\n")
            f.write("## 4. Medical Insights\n\n")
            
            if 'case_type' in df.columns:
                f.write("### Normal vs Abnormal\n")
                case_counts = df['case_type'].value_counts()
                for case_type, count in case_counts.items():
                    pct = (count / len(df)) * 100
                    f.write(f"- **{case_type}:** {count:,} ({pct:.1f}%)\n")
                f.write("\n")
            
            f.write("### Top Diagnoses\n")
            all_labels = [label for sublist in df['finding_labels'].str.split('|') for label in sublist]
            for label, count in Counter(all_labels).most_common(10):
                f.write(f"- **{label}:** {count:,}\n")
            f.write("\n")
        
        if 'patient_id' in df.columns:
            f.write("---\n\n")
            f.write("## 5. Patient-Level Statistics\n\n")
            images_per_patient = df['patient_id'].value_counts()
            f.write(f"- **Total Unique Patients:** {len(images_per_patient):,}\n")
            f.write(f"- **Average Images per Patient:** {images_per_patient.mean():.2f}\n")
            f.write(f"- **Max Images per Patient:** {images_per_patient.max()}\n\n")
        
        f.write(f"*Report generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')}*\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Configuration - Use synchronized data from sync script output
    CSV_PATH = r'd:\Medicostream\Image_csv_sync_Output\final_synced_data.csv'
    OUTPUT_FOLDER = r'd:\Medicostream\CSV_EDA_Output'
    IMAGE_FOLDER = r'd:\Medicostream\Image_data'  # Optional: for image-based analysis
    
    # Run EDA
    try:
        df = perform_comprehensive_eda(CSV_PATH, OUTPUT_FOLDER, IMAGE_FOLDER)
        
        print("\n📊 Generated Visualizations:")
        print("  1. 01_distributions.png - Distribution plots for all numerical features")
        print("  2. 02_boxplots.png - Box plots showing outliers and quartiles")
        print("  3. 03_correlation_heatmap.png - Correlation matrix heatmap")
        print("  4. 04_gender_distribution.png - Gender analysis (if applicable)")
        print("  5. 05_age_analysis.png - Age distribution analysis (if applicable)")
        print("  6. 06_gender_age_analysis.png - Gender-Age relationship (if applicable)")
        print("  7. 07_normal_vs_abnormal.png - Pie chart of Normal vs Abnormal cases")
        print("  8. 08_disease_frequency.png - Bar chart of diagnostic label frequencies")
        print("  9. 09_comorbidities.png - Distribution of multiple diagnoses")
        print("  10. 10_label_correlation.png - Heatmap of label correlations")
        print("  11. 11_patient_analysis.png - Patient-level repetition analysis")
        print("  12. 12_sample_images.png - Sample radiography images per diagnostic group")
        print("  13. 13_avg_intensity.png - Aggregate image intensity by diagnosis")
        
        print("\n📄 Generated Reports:")
        print("  • eda_report.txt - Comprehensive text report")
        print("  • eda_report.md - Markdown report")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        raise