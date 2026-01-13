import pandas as pd
import numpy as np
import re
import os
from datetime import datetime

# ============================================================================
# ENHANCED DATA CLEANING SCRIPT - MEDICAL IMAGING DATASET
# No Statistical Outlier Removal (Domain-Specific Rules Only)
# ============================================================================

def clean_column_names(df):
    """
    Standardize column names to lowercase with underscores.
    """
    df.columns = (df.columns
                  .str.strip()
                  .str.lower()
                  .str.replace(' ', '_')
                  .str.replace('-', '_')
                  .str.replace('[^a-z0-9_]', '', regex=True))
    return df

# ============================================================================
# MAIN CLEANING FUNCTION
# ============================================================================

def clean_medical_dataset(df, dataset_name="Medical Dataset"):
    """
    Clean medical imaging dataset with domain-specific validation.
    
    Steps:
    1. Clean column names
    2. Remove garbage columns
    3. Clean and validate finding labels (remove invalid entries)
    4. Clean and validate gender (M/F only)
    5. Clean and validate age (0 < age ≤ 120)
    6. Remove rows with missing/unknown categorical data
    7. Remove duplicates
    8. Apply domain-specific validation rules (NO statistical outliers)
    9. Final data type optimization
    """
    
    print(f"\n{'#'*80}")
    print(f"# CLEANING: {dataset_name}")
    print(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*80}\n")
    
    # ========================================================================
    # INITIAL STATE TRACKING
    # ========================================================================
    initial_shape = df.shape
    initial_duplicates = df.duplicated().sum()
    
    print("="*80)
    print("INITIAL DATA STATE")
    print("="*80)
    print(f"Initial Shape: {initial_shape[0]:,} rows × {initial_shape[1]} columns")
    print(f"Duplicate Rows: {initial_duplicates:,}")
    
    initial_missing = df.isnull().sum()
    if initial_missing.sum() > 0:
        print("\nMissing Values Detected:")
        for col, count in initial_missing[initial_missing > 0].items():
            pct = (count / len(df)) * 100
            print(f"  {col:<40} {count:>8,} ({pct:>6.2f}%)")
    else:
        print("\nNo missing values detected in initial data.")
    
    # Track changes
    tracking = {
        'initial_rows': df.shape[0],
        'column_cleaning': 0,
        'garbage_removed': 0,
        'invalid_labels': 0,    # New tracking metric
        'invalid_gender': 0,
        'invalid_age': 0,
        'unknown_categorical': 0,
        'duplicates': 0,
        'domain_validation': 0
    }
    
    # ========================================================================
    # STEP 1: Clean Column Names
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 1: Standardizing Column Names")
    print(f"{'─'*80}")
    
    df = clean_column_names(df)
    print(f"✓ Column names standardized to lowercase with underscores")
    
    # ========================================================================
    # STEP 2: Remove Garbage and Empty Columns
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 2: Removing Garbage and Empty Columns")
    print(f"{'─'*80}")
    
    cols_to_drop = []
    
    # A. Remove columns with garbage keywords
    garbage_keywords = ['random_code', 'unnamed', 'untitled']
    garbage_cols = [col for col in df.columns 
                    if any(keyword in col.lower() for keyword in garbage_keywords)]
    cols_to_drop.extend(garbage_cols)
    
    if garbage_cols:
        print(f"  • Found garbage columns: {garbage_cols}")
    
    # B. Remove completely empty columns (all NaN)
    empty_cols = df.columns[df.isnull().all()].tolist()
    cols_to_drop.extend(empty_cols)
    
    if empty_cols:
        print(f"  • Found empty columns (all NaN): {empty_cols}")
    
    # C. Remove columns with >95% missing data (likely useless)
    high_missing_threshold = 0.95
    high_missing_cols = []
    for col in df.columns:
        missing_pct = df[col].isnull().sum() / len(df)
        if missing_pct > high_missing_threshold:
            high_missing_cols.append(col)
            print(f"  • Column '{col}' has {missing_pct*100:.1f}% missing data")
    
    cols_to_drop.extend(high_missing_cols)
    
    # D. Remove columns with single unique value (constant columns - no information)
    constant_cols = []
    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:  # Only one unique value (ignoring NaN)
            constant_cols.append(col)
    
    cols_to_drop.extend(constant_cols)
    
    if constant_cols:
        print(f"  • Found constant columns (single value): {constant_cols}")
    
    # Remove duplicates from the drop list
    cols_to_drop = list(set(cols_to_drop))
    
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        tracking['garbage_removed'] = len(cols_to_drop)
        print(f"\n✓ Removed {len(cols_to_drop)} column(s) total: {cols_to_drop}")
    else:
        print("✓ No garbage or empty columns detected")
    
    # ========================================================================
    # STEP 3: Clean and Validate Finding Labels
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 3: Cleaning Finding Labels")
    print(f"{'─'*80}")

    if 'finding_labels' in df.columns:
        rows_before = len(df)
        invalid_labels = ['123', 'XYZ_Disease', 'Unknown_Disorder']
        # Create regex to match if any invalid label is present
        # case=False handles 'xyz_disease' vs 'XYZ_Disease'
        pattern = '|'.join([re.escape(label) for label in invalid_labels])
        
        # Identify rows containing invalid labels
        invalid_mask = df['finding_labels'].astype(str).str.contains(pattern, case=False, na=False)
        invalid_count = invalid_mask.sum()
        
        if invalid_count > 0:
            df = df[~invalid_mask]
            print(f"  • Removed {invalid_count:,} rows with invalid labels: {invalid_labels}")
        else:
            print("  ✓ No invalid finding labels found")
            
        tracking['invalid_labels'] = invalid_count
    else:
        print("⚠ Finding labels column not found")

    # ========================================================================
    # STEP 4: Clean and Validate Gender
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 4: Cleaning Gender Column")
    print(f"{'─'*80}")
    
    if 'gender' in df.columns:
        rows_before = len(df)
        
        # Normalize text
        df['gender'] = df['gender'].astype(str).str.upper().str.strip()
        
        # Map variations to standard values
        df['gender'] = df['gender'].replace({
            'MALE': 'M',
            'FEMALE': 'F',
            'NAN': np.nan,
            'NULL': np.nan,
            'UNKNOWN': np.nan,
            'NONE': np.nan
        })
        
        # Handle partial matches (e.g., "M_123" → "M")
        df.loc[df['gender'].str.startswith('M', na=False), 'gender'] = 'M'
        df.loc[df['gender'].str.startswith('F', na=False), 'gender'] = 'F'
        
        # Mark invalid values as NaN
        df.loc[~df['gender'].isin(['M', 'F']), 'gender'] = np.nan
        
        # Report gender distribution before removal
        gender_dist = df['gender'].value_counts()
        invalid_count = df['gender'].isna().sum()
        
        print(f"Gender Distribution (before removal):")
        for gender, count in gender_dist.items():
            print(f"  {gender}: {count:,}")
        if invalid_count > 0:
            print(f"  Invalid/Missing: {invalid_count:,}")
        
        tracking['invalid_gender'] = invalid_count
    else:
        print("⚠ Gender column not found")
    
    # ========================================================================
    # STEP 5: Clean and Validate Age
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 5: Cleaning Age Column")
    print(f"{'─'*80}")
    
    if 'patient_age' in df.columns:
        rows_before = len(df)
        
        # Remove non-numeric characters (like 'Y')
        df['patient_age'] = df['patient_age'].astype(str).str.replace(r'[^0-9.]', '', regex=True)
        df['patient_age'] = pd.to_numeric(df['patient_age'], errors='coerce')
        
        # Domain-specific validation: 0 < age ≤ 120
        invalid_age = ((df['patient_age'].isna()) | 
                       (df['patient_age'] <= 0) | 
                       (df['patient_age'] > 120))
        
        invalid_age_count = invalid_age.sum()
        
        if invalid_age_count > 0:
            print(f"Found {invalid_age_count:,} invalid ages:")
            print(f"  • Age ≤ 0 or Age > 120 or Missing")
        
        # Mark invalid ages as NaN (will be removed in next step)
        df.loc[invalid_age, 'patient_age'] = np.nan
        
        tracking['invalid_age'] = invalid_age_count
        
        # Show age distribution
        if df['patient_age'].notna().sum() > 0:
            print(f"\nAge Statistics (valid ages only):")
            print(f"  Min: {df['patient_age'].min():.0f}")
            print(f"  Max: {df['patient_age'].max():.0f}")
            print(f"  Mean: {df['patient_age'].mean():.1f}")
            print(f"  Median: {df['patient_age'].median():.0f}")
    else:
        print("⚠ Patient age column not found")
    
    # ========================================================================
    # STEP 6: Handle Missing Values
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 6: Handling Missing Values")
    print(f"{'─'*80}")
    
    # A. Fill numeric columns with median (except age - already handled)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != 'patient_age']
    
    if len(numeric_cols) > 0:
        for col in numeric_cols:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f"  • {col}: Filled {missing_count:,} values with median ({median_val:.2f})")
    
    # B. Remove rows with missing categorical data (including gender/age)
    print(f"\n  Removing rows with missing categorical/demographic data...")
    rows_before = len(df)
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if 'gender' in df.columns:
        categorical_cols.append('gender')
    if 'patient_age' in df.columns:
        categorical_cols.append('patient_age')
    
    # Remove duplicates from list
    categorical_cols = list(set(categorical_cols))
    
    df = df.dropna(subset=categorical_cols)
    rows_removed = rows_before - len(df)
    tracking['unknown_categorical'] = rows_removed
    
    print(f"  ✓ Removed {rows_removed:,} rows with missing/unknown categorical data")
    
    # ========================================================================
    # STEP 7: Remove Duplicates
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 7: Removing Duplicate Rows")
    print(f"{'─'*80}")
    
    rows_before = len(df)
    df = df.drop_duplicates()
    rows_removed = rows_before - len(df)
    tracking['duplicates'] = rows_removed
    
    print(f"✓ Removed {rows_removed:,} duplicate rows")
    
    # ========================================================================
    # STEP 8: Domain-Specific Validation (NO Statistical Outliers)
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 8: Domain-Specific Validation")
    print(f"{'─'*80}")
    
    rows_before = len(df)
    
    # Medical imaging datasets don't need statistical outlier removal because:
    # 1. Image dimensions are standardized (512, 1024, 2048, etc.)
    # 2. Pixel spacing values are equipment-specific
    # 3. Age already validated with domain rules (0 < age ≤ 120)
    
    print("✓ Skipping statistical outlier removal (inappropriate for medical imaging)")
    print("  Reason: Image dimensions and spacing are standardized values")
    print("  Reason: Age already validated with domain-specific rules")
    
    # Ensure image dimensions are positive (if columns exist)
    if 'originalimagewidth' in df.columns:
        invalid_width = df['originalimagewidth'] <= 0
        if invalid_width.sum() > 0:
            df = df[~invalid_width]
            print(f"  • Removed {invalid_width.sum()} rows with invalid image width")
            
    if 'originalimageheight' in df.columns:
        invalid_height = df['originalimageheight'] <= 0
        if invalid_height.sum() > 0:
            df = df[~invalid_height]
            print(f"  • Removed {invalid_height.sum()} rows with invalid image height")
    
    rows_removed = rows_before - len(df)
    tracking['domain_validation'] = rows_removed
    
    if rows_removed == 0:
        print("  ✓ All data passes domain validation")
    
    # ========================================================================
    # STEP 9: Final Data Type Conversion
    # ========================================================================
    print(f"\n{'─'*80}")
    print("STEP 9: Final Data Type Optimization")
    print(f"{'─'*80}")
    
    if 'patient_age' in df.columns:
        df['patient_age'] = df['patient_age'].astype(int)
        print("✓ Age converted to integer")
    
    # ========================================================================
    # FINAL REPORT
    # ========================================================================
    print(f"\n{'='*80}")
    print("FINAL CLEANING REPORT")
    print(f"{'='*80}\n")
    
    print(f"1. Initial Rows:                    {tracking['initial_rows']:>10,}")
    print(f"   ├─ Garbage columns removed:      {tracking['garbage_removed']:>10}")
    print(f"   ├─ Invalid labels removed:       {tracking['invalid_labels']:>10,}")
    print(f"   ├─ Invalid gender values:        {tracking['invalid_gender']:>10,}")
    print(f"   ├─ Invalid age values:           {tracking['invalid_age']:>10,}")
    print(f"   ├─ Missing categorical data:     {tracking['unknown_categorical']:>10,}")
    print(f"   ├─ Duplicate rows:               {tracking['duplicates']:>10,}")
    print(f"   └─ Domain validation failures:   {tracking['domain_validation']:>10,}")
    print(f"\n{'─'*80}")
    
    total_removed = tracking['initial_rows'] - len(df)
    pct_removed = (total_removed / tracking['initial_rows']) * 100
    
    print(f"2. TOTAL ROWS REMOVED:              {total_removed:>10,} ({pct_removed:.2f}%)")
    print(f"3. FINAL DATASET:                   {len(df):>10,} rows × {len(df.columns)} columns")
    
    print(f"\n{'─'*80}")
    print("Final Data Quality Checks:")
    print(f"{'─'*80}")
    
    missing_check = df.isnull().sum().sum()
    print(f"  • Total missing values: {missing_check} {'✓' if missing_check == 0 else '⚠'}")
    print(f"  • Duplicate rows: {df.duplicated().sum()} ✓")
    
    if 'gender' in df.columns:
        gender_final = df['gender'].value_counts()
        print(f"  • Gender distribution:")
        for gender, count in gender_final.items():
            pct = (count / len(df)) * 100
            print(f"      {gender}: {count:,} ({pct:.1f}%)")
            
    if 'patient_age' in df.columns:
        print(f"  • Age range: {df['patient_age'].min()} - {df['patient_age'].max()} years")
        print(f"  • Mean age: {df['patient_age'].mean():.1f} years")
        
    print(f"\n{'='*80}\n")
    
    return df, tracking

# ============================================================================
# MAIN EXECUTION
# ============================================================================

# Configuration - Local paths
file_path = r'd:\Medicostream\Data_Entry.csv'
output_dir = r'd:\Medicostream\Data_Preprocessing_Output'

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

try:
    df = pd.read_csv(file_path)
    # Clean the dataset
    df_cleaned, tracking_stats = clean_medical_dataset(df, "Medical Imaging Dataset")

    # ============================================================================
    # SAVE OUTPUTS
    # ============================================================================

    # Save cleaned dataset
    output_filename = os.path.join(output_dir, 'cleaned_data_final.csv')
    df_cleaned.to_csv(output_filename, index=False)

    # ============================================================================
    # SAVE CLEANING REPORT AS TEXT FILE
    # ============================================================================

    def save_cleaning_report(df_original, df_cleaned, tracking_dict, filename='cleaning_report.txt'):
        """
        Save a comprehensive cleaning report as a text file.
        """
        with open(filename, 'w', encoding='utf-8') as f:
            # Header
            f.write("="*80 + "\n")
            f.write(" "*20 + "DATA CLEANING COMPREHENSIVE REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset: Medical Imaging Dataset\n\n")

            # Executive Summary
            f.write("="*80 + "\n")
            f.write("EXECUTIVE SUMMARY\n")
            f.write("="*80 + "\n\n")

            total_removed = tracking_dict['initial_rows'] - len(df_cleaned)
            pct_removed = (total_removed / tracking_dict['initial_rows']) * 100

            f.write(f"Initial Dataset Size:        {tracking_dict['initial_rows']:>10,} rows\n")
            f.write(f"Final Dataset Size:          {len(df_cleaned):>10,} rows\n")
            f.write(f"Total Rows Removed:          {total_removed:>10,} rows ({pct_removed:.2f}%)\n")
            f.write(f"Columns in Final Dataset:    {len(df_cleaned.columns):>10}\n\n")

            # Detailed Breakdown
            f.write("="*80 + "\n")
            f.write("DETAILED CLEANING BREAKDOWN\n")
            f.write("="*80 + "\n\n")

            f.write("1. Column Cleaning\n")
            f.write(f"   └─ Garbage columns removed: {tracking_dict['garbage_removed']}\n\n")

            f.write("2. Data Validation\n")
            f.write(f"   ├─ Invalid labels removed:       {tracking_dict.get('invalid_labels', 0):>10,}\n")
            f.write(f"   ├─ Invalid gender values:        {tracking_dict['invalid_gender']:>10,}\n")
            f.write(f"   ├─ Invalid age values:           {tracking_dict['invalid_age']:>10,}\n")
            f.write(f"   └─ Domain validation fails:      {tracking_dict['domain_validation']:>10,}\n\n")

            f.write("3. Data Quality Issues\n")
            f.write(f"   ├─ Missing categorical data:     {tracking_dict['unknown_categorical']:>10,}\n")
            f.write(f"   └─ Duplicate rows:               {tracking_dict['duplicates']:>10,}\n\n")

            # Missing Values Analysis
            f.write("="*80 + "\n")
            f.write("MISSING VALUES ANALYSIS\n")
            f.write("="*80 + "\n\n")

            initial_missing = df_original.isnull().sum()
            if initial_missing.sum() > 0:
                f.write("Before Cleaning:\n")
                for col, count in initial_missing[initial_missing > 0].items():
                    pct = (count / len(df_original)) * 100
                    f.write(f"  • {col:<40} {count:>8,} ({pct:>6.2f}%)\n")
            else:
                f.write("Before Cleaning: No missing values detected\n")

            f.write("\nAfter Cleaning:\n")
            final_missing = df_cleaned.isnull().sum().sum()
            f.write(f"  • Total missing values: {final_missing} ✓\n\n")

            # Data Quality Metrics
            f.write("="*80 + "\n")
            f.write("FINAL DATA QUALITY METRICS\n")
            f.write("="*80 + "\n\n")

            f.write(f"Dataset Shape:          {len(df_cleaned):,} rows × {len(df_cleaned.columns)} columns\n")
            f.write(f"Missing Values:         {df_cleaned.isnull().sum().sum()}\n")
            f.write(f"Duplicate Rows:         {df_cleaned.duplicated().sum()}\n\n")

            # Gender Distribution
            if 'gender' in df_cleaned.columns:
                f.write("Gender Distribution:\n")
                gender_counts = df_cleaned['gender'].value_counts()
                for gender, count in gender_counts.items():
                    pct = (count / len(df_cleaned)) * 100
                    f.write(f"  • {gender}: {count:,} ({pct:.1f}%)\n")
                f.write("\n")

            # Age Statistics
            if 'patient_age' in df_cleaned.columns:
                f.write("Age Statistics:\n")
                f.write(f"  • Minimum Age:   {df_cleaned['patient_age'].min()}\n")
                f.write(f"  • Maximum Age:   {df_cleaned['patient_age'].max()}\n")
                f.write(f"  • Mean Age:      {df_cleaned['patient_age'].mean():.1f}\n")
                f.write(f"  • Median Age:    {df_cleaned['patient_age'].median():.0f}\n")
                f.write(f"  • Std Dev:       {df_cleaned['patient_age'].std():.1f}\n\n")

            # Column Information
            f.write("="*80 + "\n")
            f.write("COLUMN INFORMATION\n")
            f.write("="*80 + "\n\n")

            f.write(f"Total Columns: {len(df_cleaned.columns)}\n\n")
            f.write("Column Names:\n")
            for i, col in enumerate(df_cleaned.columns, 1):
                f.write(f"  {i:>2}. {col}\n")
            f.write("\n")

            # Data Types
            f.write("Data Types:\n")
            dtype_counts = df_cleaned.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                f.write(f"  • {dtype}: {count} columns\n")
            f.write("\n")

            # Cleaning Methodology
            f.write("="*80 + "\n")
            f.write("CLEANING METHODOLOGY\n")
            f.write("="*80 + "\n\n")

            f.write("Steps Applied:\n")
            f.write("  1. Column name standardization (lowercase, underscores)\n")
            f.write("  2. Garbage column removal (random_code, unnamed, etc.)\n")
            f.write("  3. Finding labels validation (invalid labels removed)\n")
            f.write("  4. Gender validation (M/F only, invalid → removed)\n")
            f.write("  5. Age validation (0 < age ≤ 120, invalid → removed)\n")
            f.write("  6. Numeric missing values filled with median\n")
            f.write("  7. Rows with missing categorical data removed\n")
            f.write("  8. Duplicate rows removed\n")
            f.write("  9. Domain-specific validation (positive dimensions)\n\n")

            f.write("Note on Outlier Removal:\n")
            f.write("  Statistical outlier removal (IQR method) was NOT applied because:\n")
            f.write("  • Image dimensions are standardized values (512, 1024, 2048, etc.)\n")
            f.write("  • Pixel spacing values are equipment-specific specifications\n")
            f.write("  • Age already validated with domain-specific rules\n")
            f.write("  • Statistical methods would incorrectly flag valid medical data\n\n")

            # Sample Data
            f.write("="*80 + "\n")
            f.write("SAMPLE DATA (First 5 Rows)\n")
            f.write("="*80 + "\n\n")
            f.write(df_cleaned.head(5).to_string())
            f.write("\n\n")

            # Statistical Summary
            f.write("="*80 + "\n")
            f.write("STATISTICAL SUMMARY (Numeric Columns)\n")
            f.write("="*80 + "\n\n")
            f.write(df_cleaned.describe().to_string())
            f.write("\n\n")

            # Footer
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
            f.write(f"\nReport saved as: {filename}\n")
            f.write(f"Cleaned data saved as: {output_filename}\n")

    # Save the text report
    report_filename = os.path.join(output_dir, 'cleaning_report.txt')
    save_cleaning_report(df, df_cleaned, tracking_stats, report_filename)

    # ============================================================================
    # SAVE MARKDOWN REPORT
    # ============================================================================

    def save_markdown_report(df_original, df_cleaned, tracking_dict, filename='cleaning_report.md'):
        """
        Save a comprehensive cleaning report as a Markdown file.
        """
        with open(filename, 'w', encoding='utf-8') as f:
            # Header
            f.write("# Data Cleaning Comprehensive Report\n\n")
            f.write(f"**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
            f.write(f"**Dataset:** Medical Imaging Dataset  \n\n")
            f.write("---\n\n")

            # Executive Summary
            f.write("## Executive Summary\n\n")

            total_removed = tracking_dict['initial_rows'] - len(df_cleaned)
            pct_removed = (total_removed / tracking_dict['initial_rows']) * 100

            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            f.write(f"| Initial Dataset Size | {tracking_dict['initial_rows']:,} rows |\n")
            f.write(f"| Final Dataset Size | {len(df_cleaned):,} rows |\n")
            f.write(f"| Total Rows Removed | {total_removed:,} rows ({pct_removed:.2f}%) |\n")
            f.write(f"| Columns in Final Dataset | {len(df_cleaned.columns)} |\n\n")

            # Detailed Breakdown
            f.write("---\n\n")
            f.write("## Detailed Cleaning Breakdown\n\n")

            f.write("### 1. Column Cleaning\n")
            f.write(f"- Garbage columns removed: **{tracking_dict['garbage_removed']}**\n\n")

            f.write("### 2. Data Validation\n")
            f.write(f"- Invalid labels removed: **{tracking_dict.get('invalid_labels', 0):,}**\n")
            f.write(f"- Invalid gender values: **{tracking_dict['invalid_gender']:,}**\n")
            f.write(f"- Invalid age values: **{tracking_dict['invalid_age']:,}**\n")
            f.write(f"- Domain validation failures: **{tracking_dict['domain_validation']:,}**\n\n")

            f.write("### 3. Data Quality Issues\n")
            f.write(f"- Missing categorical data: **{tracking_dict['unknown_categorical']:,}**\n")
            f.write(f"- Duplicate rows: **{tracking_dict['duplicates']:,}**\n\n")

            # Missing Values Analysis
            f.write("---\n\n")
            f.write("## Missing Values Analysis\n\n")

            f.write("### Before Cleaning\n\n")
            initial_missing = df_original.isnull().sum()
            if initial_missing.sum() > 0:
                f.write("| Column | Missing Count | Percentage |\n")
                f.write("|--------|---------------|------------|\n")
                for col, count in initial_missing[initial_missing > 0].items():
                    pct = (count / len(df_original)) * 100
                    f.write(f"| {col} | {count:,} | {pct:.2f}% |\n")
            else:
                f.write("✅ No missing values detected\n")

            f.write("\n### After Cleaning\n\n")
            final_missing = df_cleaned.isnull().sum().sum()
            f.write(f"✅ **Total missing values:** {final_missing}\n\n")

            # Data Quality Metrics
            f.write("---\n\n")
            f.write("## Final Data Quality Metrics\n\n")

            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            f.write(f"| Dataset Shape | {len(df_cleaned):,} rows × {len(df_cleaned.columns)} columns |\n")
            f.write(f"| Missing Values | {df_cleaned.isnull().sum().sum()} |\n")
            f.write(f"| Duplicate Rows | {df_cleaned.duplicated().sum()} |\n\n")

            # Gender Distribution
            if 'gender' in df_cleaned.columns:
                f.write("### Gender Distribution\n\n")
                f.write("| Gender | Count | Percentage |\n")
                f.write("|--------|-------|------------|\n")
                gender_counts = df_cleaned['gender'].value_counts()
                for gender, count in gender_counts.items():
                    pct = (count / len(df_cleaned)) * 100
                    f.write(f"| {gender} | {count:,} | {pct:.1f}% |\n")
                f.write("\n")

            # Age Statistics
            if 'patient_age' in df_cleaned.columns:
                f.write("### Age Statistics\n\n")
                f.write("| Statistic | Value |\n")
                f.write("|-----------|-------|\n")
                f.write(f"| Minimum Age | {df_cleaned['patient_age'].min()} |\n")
                f.write(f"| Maximum Age | {df_cleaned['patient_age'].max()} |\n")
                f.write(f"| Mean Age | {df_cleaned['patient_age'].mean():.1f} |\n")
                f.write(f"| Median Age | {df_cleaned['patient_age'].median():.0f} |\n")
                f.write(f"| Std Dev | {df_cleaned['patient_age'].std():.1f} |\n\n")

            # Column Information
            f.write("---\n\n")
            f.write("## Column Information\n\n")
            f.write(f"**Total Columns:** {len(df_cleaned.columns)}\n\n")

            f.write("### Column Names\n\n")
            for i, col in enumerate(df_cleaned.columns, 1):
                f.write(f"{i}. `{col}`\n")
            f.write("\n")

            # Data Types
            f.write("### Data Types Distribution\n\n")
            dtype_counts = df_cleaned.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                f.write(f"- **{dtype}**: {count} columns\n")
            f.write("\n")

            # Cleaning Methodology
            f.write("---\n\n")
            f.write("## Cleaning Methodology\n\n")

            f.write("### Steps Applied\n\n")
            f.write("1. **Column name standardization** (lowercase, underscores)\n")
            f.write("2. **Garbage column removal** (random_code, unnamed, etc.)\n")
            f.write("3. **Finding labels validation** (invalid labels removed)\n")
            f.write("4. **Gender validation** (M/F only, invalid → removed)\n")
            f.write("5. **Age validation** (0 < age ≤ 120, invalid → removed)\n")
            f.write("6. **Numeric missing values** filled with median\n")
            f.write("7. **Rows with missing categorical data** removed\n")
            f.write("8. **Duplicate rows** removed\n")
            f.write("9. **Domain-specific validation** (positive dimensions)\n\n")

            f.write("### Note on Outlier Removal\n\n")
            f.write("> ⚠️ **Statistical outlier removal (IQR method) was NOT applied** because:\n")
            f.write("> - Image dimensions are standardized values (512, 1024, 2048, etc.)\n")
            f.write("> - Pixel spacing values are equipment-specific specifications\n")
            f.write("> - Age already validated with domain-specific rules\n")
            f.write("> - Statistical methods would incorrectly flag valid medical data\n\n")

            # Sample Data
            f.write("---\n\n")
            f.write("## Sample Data (First 5 Rows)\n\n")
            f.write("```\n")
            f.write(df_cleaned.head(5).to_string())
            f.write("\n```\n\n")

            # Statistical Summary
            f.write("---\n\n")
            f.write("## Statistical Summary (Numeric Columns)\n\n")
            f.write("```\n")
            f.write(df_cleaned.describe().to_string())
            f.write("\n```\n\n")

            # Footer
            f.write("---\n\n")
            f.write("## Files Generated\n\n")
            f.write(f"- 📄 **Report (Text):** `cleaning_report.txt`\n")
            f.write(f"- 📄 **Report (Markdown):** `{filename}`\n")
            f.write(f"- 📊 **Cleaned Data:** `{output_filename}`\n\n")
            f.write(f"*Report generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')}*\n")

    # Save the markdown report
    markdown_filename = os.path.join(output_dir, 'cleaning_report.md')
    save_markdown_report(df, df_cleaned, tracking_stats, markdown_filename)

    # ============================================================================
    # FINAL SUMMARY FUNCTION
    # ============================================================================

    def print_final_summary():
        """
        Print a final summary of all outputs generated.
        """
        print(f"\n{'='*80}")
        print(" "*25 + "🎉 CLEANING COMPLETED SUCCESSFULLY")
        print(f"{'='*80}\n")
        
        print("📁 FILES GENERATED:")
        print(f"  1. ✅ {output_filename:<35} - Cleaned dataset (CSV)")
        print(f"  2. ✅ {report_filename:<35} - Cleaning report (TXT)")
        print(f"  3. ✅ {markdown_filename:<35} - Cleaning report (MD)")
        
        print(f"\n{'─'*80}")
        print("📊 FINAL DATASET PREVIEW:")
        print(f"{'─'*80}\n")
        print(df_cleaned.head(10))
        
        print(f"\n{'─'*80}")
        print("📋 COLUMNS:")
        print(f"{'─'*80}")
        for i, col in enumerate(df_cleaned.columns, 1):
            print(f"  {i:>2}. {col}")
            
        print(f"\n{'─'*80}")
        print(f"✓ All outputs saved successfully!")
        print(f"{'─'*80}\n")

    # Call final summary
    print_final_summary()

    print("Cleanup completed successfully.")
    
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
except Exception as e:
    print(f"An error occurred: {e}")