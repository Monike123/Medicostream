"""
COMPREHENSIVE HYPOTHESIS TESTING FRAMEWORK
Medical Imaging Dataset - Chest Disease Analysis

Hypotheses:
1. H0: Male patients have higher prevalence of chest diseases than female patients
   H1: Male patients do NOT have higher chest disease prevalence
   
2. H0: Lung diseases exhibit high co-occurrence rates
   H1: Lung diseases do NOT exhibit high co-occurrence rates
   
3. H0: Older patients (age > 50) have more severe diseases (multiple findings)
   H1: Age does NOT significantly affect disease severity
   
4. H0: PA (Posteroanterior) view detects more diseases than AP (Anteroposterior) view
   H1: View position does NOT significantly affect disease detection rate
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind
from datetime import datetime
from itertools import combinations
import os
import warnings
warnings.filterwarnings('ignore')


class HypothesisTester:
    """
    Comprehensive hypothesis testing for medical imaging dataset.
    Tests 4 hypotheses with proper statistical methods and visualizations.
    """
    
    def __init__(self, csv_path, output_folder='hypothesis_outputs'):
        """Initialize the hypothesis tester."""
        self.csv_path = csv_path
        self.output_folder = output_folder
        self.df = None
        self.results = {}
        self.unique_diseases = []
        self.disease_counts = {}
        
        # Create output folder
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n{'#'*80}")
        print(f"# COMPREHENSIVE HYPOTHESIS TESTING")
        print(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'#'*80}\n")
    
    def load_and_prepare_data(self):
        """Load and prepare data for hypothesis testing."""
        print("="*80)
        print("DATA PREPARATION")
        print("="*80 + "\n")
        
        self.df = pd.read_csv(self.csv_path)
        print(f"✓ Dataset loaded: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns\n")
        
        # Parse finding_labels (diseases)
        print("Preparing disease data...")
        
        # Split multiple diseases and create binary columns
        all_diseases = []
        for findings in self.df['finding_labels'].dropna():
            diseases = [d.strip() for d in str(findings).split('|')]
            all_diseases.extend(diseases)
        
        unique_diseases = sorted(set(all_diseases))
        print(f"✓ Found {len(unique_diseases)} unique diseases/findings")
        
        # Create binary columns for each disease
        for disease in unique_diseases:
            col_name = f'has_{disease.lower().replace(" ", "_")}'
            self.df[col_name] = self.df['finding_labels'].apply(
                lambda x: 1 if disease in str(x) else 0
            )
        
        # Count total diseases per patient
        self.df['disease_count'] = self.df['finding_labels'].apply(
            lambda x: len([d.strip() for d in str(x).split('|') if d.strip() and d.strip() != 'No Finding']) 
            if pd.notna(x) and 'No Finding' not in str(x) else 0
        )
        
        # Mark patients with multiple diseases
        self.df['has_multiple_diseases'] = (self.df['disease_count'] > 1).astype(int)
        
        # Mark if has any disease (not "No Finding")
        self.df['has_any_disease'] = self.df['finding_labels'].apply(
            lambda x: 0 if pd.isna(x) or 'No Finding' in str(x) else 1
        )
        
        print(f"✓ Disease columns created")
        print(f"✓ Patients with any disease: {self.df['has_any_disease'].sum():,}")
        print(f"✓ Patients with multiple diseases: {self.df['has_multiple_diseases'].sum():,}")
        
        # Build disease counts
        disease_counts = {}
        for disease in unique_diseases:
            col_name = f'has_{disease.lower().replace(" ", "_")}'
            disease_counts[disease] = self.df[col_name].sum()
        
        # Show disease distribution
        print("\nTop 10 Most Common Findings:")
        sorted_diseases = sorted(disease_counts.items(), key=lambda x: x[1], reverse=True)
        for i, (disease, count) in enumerate(sorted_diseases[:10], 1):
            pct = (count / len(self.df)) * 100
            print(f"  {i:>2}. {disease:<30} {count:>6,} ({pct:>5.2f}%)")
        
        self.unique_diseases = unique_diseases
        self.disease_counts = disease_counts
        
        print("\n" + "="*80 + "\n")
        return self.df
    
    # =========================================================================
    # HYPOTHESIS 1: GENDER AND DISEASE PREVALENCE
    # =========================================================================
    def hypothesis_1_gender_disease_prevalence(self):
        """
        HYPOTHESIS 1: Gender and Disease Prevalence
        H0: Male patients have higher prevalence of chest diseases than female patients
        H1: Male patients do NOT have higher prevalence of chest diseases
        """
        print("="*80)
        print("HYPOTHESIS 1: GENDER AND DISEASE PREVALENCE")
        print("="*80 + "\n")
        
        print("Research Question:")
        print("  Do male patients exhibit higher rates of chest diseases compared to females?")
        print("\nHypotheses:")
        print("  H0: Male patients have HIGHER disease prevalence (rate_male > rate_female)")
        print("  H1: Male patients do NOT have higher disease prevalence")
        print("\nSignificance Level: α = 0.05")
        
        # Calculate prevalence rates
        male_df = self.df[self.df['gender'] == 'M']
        female_df = self.df[self.df['gender'] == 'F']
        
        male_with_disease = male_df['has_any_disease'].sum()
        male_total = len(male_df)
        female_with_disease = female_df['has_any_disease'].sum()
        female_total = len(female_df)
        
        male_prevalence = (male_with_disease / male_total) * 100 if male_total > 0 else 0
        female_prevalence = (female_with_disease / female_total) * 100 if female_total > 0 else 0
        
        print(f"\n{'─'*80}")
        print("Descriptive Statistics:")
        print(f"{'─'*80}")
        print(f"\nMale Patients:")
        print(f"  Total: {male_total:,}")
        print(f"  With disease: {male_with_disease:,}")
        print(f"  Prevalence: {male_prevalence:.2f}%")
        
        print(f"\nFemale Patients:")
        print(f"  Total: {female_total:,}")
        print(f"  With disease: {female_with_disease:,}")
        print(f"  Prevalence: {female_prevalence:.2f}%")
        
        print(f"\nDifference: {abs(male_prevalence - female_prevalence):.2f}%")
        
        # Chi-square test for independence
        print(f"\n{'─'*80}")
        print("Statistical Test: Chi-Square Test of Independence")
        print(f"{'─'*80}")
        
        contingency_table = pd.crosstab(
            self.df['gender'],
            self.df['has_any_disease'],
            margins=True
        )
        
        print("\nContingency Table:")
        print(contingency_table)
        
        # Perform chi-square test
        chi2, p_value, dof, expected = chi2_contingency(
            contingency_table.iloc[:-1, :-1]
        )
        
        print(f"\nTest Results:")
        print(f"  Chi-square statistic: {chi2:.4f}")
        print(f"  Degrees of freedom: {dof}")
        print(f"  P-value: {p_value:.6f}")
        
        # Effect size (Cramér's V)
        n = contingency_table.iloc[:-1, :-1].sum().sum()
        cramers_v = np.sqrt(chi2 / n) if n > 0 else 0
        print(f"  Cramér's V (effect size): {cramers_v:.4f}")
        
        # Interpretation
        print(f"\n{'─'*80}")
        print("Interpretation:")
        print(f"{'─'*80}")
        
        if p_value < 0.05:
            if male_prevalence > female_prevalence:
                conclusion = "SUPPORTED"
                print(f"✓ REJECT H1 (Support H0)")
                print(f"  Male patients DO have significantly higher disease prevalence")
            else:
                conclusion = "REJECTED"
                print(f"✓ REJECT H0 (Support H1)")
                print(f"  Male patients do NOT have higher disease prevalence")
        else:
            conclusion = "INCONCLUSIVE"
            print(f"✗ FAIL TO REJECT H0")
            print(f"  Insufficient evidence to conclude gender difference")
        
        print(f"  Evidence: p-value = {p_value:.6f} {'<' if p_value < 0.05 else '>'} 0.05")
        
        # Effect size interpretation
        if cramers_v < 0.1:
            effect = "negligible"
        elif cramers_v < 0.3:
            effect = "small"
        elif cramers_v < 0.5:
            effect = "medium"
        else:
            effect = "large"
        print(f"  Effect size: {effect}")
        
        # Visualization
        self._visualize_hypothesis_1(male_prevalence, female_prevalence,
                                     male_with_disease, male_total,
                                     female_with_disease, female_total,
                                     p_value, cramers_v, conclusion)
        
        # Store results
        self.results['hypothesis_1'] = {
            'conclusion': conclusion,
            'p_value': p_value,
            'chi2': chi2,
            'cramers_v': cramers_v,
            'male_prevalence': male_prevalence,
            'female_prevalence': female_prevalence
        }
        
        print("\n" + "="*80 + "\n")
    
    def _visualize_hypothesis_1(self, male_prev, female_prev, male_disease,
                                male_total, female_disease, female_total,
                                p_value, cramers_v, conclusion):
        """Create visualizations for Hypothesis 1."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Prevalence comparison
        genders = ['Male', 'Female']
        prevalences = [male_prev, female_prev]
        colors = ['#3498db', '#e74c3c']
        
        bars = axes[0, 0].bar(genders, prevalences, color=colors, alpha=0.7,
                             edgecolor='black', linewidth=2)
        axes[0, 0].set_ylabel('Disease Prevalence (%)', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Disease Prevalence by Gender', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylim(0, max(prevalences) * 1.3 if max(prevalences) > 0 else 100)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, prev in zip(bars, prevalences):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                          f'{prev:.2f}%', ha='center', va='bottom',
                          fontsize=11, fontweight='bold')
        
        # Significance indicator
        if p_value < 0.05:
            y_max = max(prevalences) * 1.15
            axes[0, 0].plot([0, 1], [y_max, y_max], 'k-', linewidth=2)
            sig = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*'
            axes[0, 0].text(0.5, y_max, sig, ha='center', va='bottom',
                          fontsize=16, fontweight='bold')
        
        # Plot 2: Stacked bar chart
        x = np.arange(len(genders))
        width = 0.6
        
        with_disease = [male_disease, female_disease]
        without_disease = [male_total - male_disease, female_total - female_disease]
        
        axes[0, 1].bar(x, with_disease, width, label='With Disease',
                      color='#e74c3c', alpha=0.8)
        axes[0, 1].bar(x, without_disease, width, bottom=with_disease,
                      label='Without Disease', color='#2ecc71', alpha=0.8)
        
        axes[0, 1].set_ylabel('Number of Patients', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Disease Distribution by Gender', fontsize=14, fontweight='bold')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(genders)
        axes[0, 1].legend(loc='upper right')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Pie charts side by side
        male_pcts = [male_disease, male_total - male_disease]
        female_pcts = [female_disease, female_total - female_disease]
        
        axes[1, 0].pie(male_pcts, labels=['Disease', 'Healthy'], autopct='%1.1f%%',
                      colors=['#e74c3c', '#2ecc71'], startangle=90, explode=[0.05, 0])
        axes[1, 0].set_title('Male Distribution', fontsize=14, fontweight='bold')
        
        # Plot 4: Statistical summary
        axes[1, 1].axis('off')
        
        summary_text = f"""
HYPOTHESIS 1: STATISTICAL SUMMARY

Test: Chi-Square Test of Independence
Significance Level: α = 0.05

Results:
• Chi-square: {self.results.get('hypothesis_1', {}).get('chi2', 0):.4f}
• P-value: {p_value:.6f}
• Cramér's V: {cramers_v:.4f}
• Conclusion: {conclusion}

Male Prevalence: {male_prev:.2f}%
Female Prevalence: {female_prev:.2f}%
Difference: {abs(male_prev - female_prev):.2f}%

{'✓ H0 SUPPORTED' if conclusion == 'SUPPORTED' else '✗ H0 REJECTED' if conclusion == 'REJECTED' else '? INCONCLUSIVE'}
Male patients {'DO' if conclusion == 'SUPPORTED' else 'DO NOT'} have
significantly higher disease prevalence
        """
        
        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11,
                       verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('HYPOTHESIS 1: Gender and Disease Prevalence Analysis',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/hypothesis_1_gender_disease.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Visualization saved: hypothesis_1_gender_disease.png")
    
    # =========================================================================
    # HYPOTHESIS 2: DISEASE CO-OCCURRENCE
    # =========================================================================
    def hypothesis_2_disease_cooccurrence(self):
        """
        HYPOTHESIS 2: Disease Co-occurrence
        H0: Lung diseases exhibit high co-occurrence rates (>30%)
        H1: Lung diseases do NOT exhibit high co-occurrence rates
        """
        print("="*80)
        print("HYPOTHESIS 2: DISEASE CO-OCCURRENCE")
        print("="*80 + "\n")
        
        print("Research Question:")
        print("  Do lung diseases frequently occur together in the same patient?")
        print("\nHypotheses:")
        print("  H0: Lung diseases exhibit HIGH co-occurrence rates (>30%)")
        print("  H1: Lung diseases do NOT exhibit high co-occurrence rates")
        print("\nSignificance Level: α = 0.05")
        print("Threshold: Co-occurrence rate > 30% indicates 'high' co-occurrence")
        
        # Calculate co-occurrence statistics
        print(f"\n{'─'*80}")
        print("Co-occurrence Analysis:")
        print(f"{'─'*80}")
        
        patients_with_disease = self.df[self.df['has_any_disease'] == 1]
        total_with_disease = len(patients_with_disease)
        patients_with_multiple = self.df['has_multiple_diseases'].sum()
        
        if total_with_disease == 0:
            print("  ⚠ No patients with disease found")
            self.results['hypothesis_2'] = {'conclusion': 'INSUFFICIENT_DATA', 'p_value': 1.0}
            return
        
        cooccurrence_rate = (patients_with_multiple / total_with_disease) * 100
        
        print(f"\nTotal patients with at least one disease: {total_with_disease:,}")
        print(f"Patients with multiple diseases: {patients_with_multiple:,}")
        print(f"Co-occurrence rate: {cooccurrence_rate:.2f}%")
        
        # Disease count distribution
        print(f"\nDisease Count Distribution:")
        disease_dist = self.df[self.df['has_any_disease'] == 1]['disease_count'].value_counts().sort_index()
        for count, freq in disease_dist.items():
            pct = (freq / total_with_disease) * 100
            print(f"  {count} disease(s): {freq:>6,} ({pct:>5.2f}%)")
        
        # Pairwise co-occurrence matrix
        print(f"\n{'─'*80}")
        print("Pairwise Disease Co-occurrence:")
        print(f"{'─'*80}")
        
        # Get top diseases (excluding No Finding)
        top_diseases = [(d, c) for d, c in sorted(self.disease_counts.items(),
                       key=lambda x: x[1], reverse=True) if d != 'No Finding'][:10]
        
        cooccurrence_matrix = pd.DataFrame(
            index=[d[0] for d in top_diseases],
            columns=[d[0] for d in top_diseases],
            dtype=float
        )
        
        for disease1, _ in top_diseases:
            col1 = f'has_{disease1.lower().replace(" ", "_")}'
            for disease2, _ in top_diseases:
                col2 = f'has_{disease2.lower().replace(" ", "_")}'
                
                if disease1 == disease2:
                    cooccurrence_matrix.loc[disease1, disease2] = np.nan
                else:
                    both = ((self.df[col1] == 1) & (self.df[col2] == 1)).sum()
                    disease1_total = self.df[col1].sum()
                    
                    if disease1_total > 0:
                        rate = (both / disease1_total) * 100
                        cooccurrence_matrix.loc[disease1, disease2] = rate
                    else:
                        cooccurrence_matrix.loc[disease1, disease2] = 0
        
        # Find top pairs
        print("\nTop 5 Disease Pairs with Highest Co-occurrence:")
        pairs = []
        for i, disease1 in enumerate(cooccurrence_matrix.index):
            for j, disease2 in enumerate(cooccurrence_matrix.columns):
                if i < j:
                    rate = cooccurrence_matrix.loc[disease1, disease2]
                    if not pd.isna(rate):
                        pairs.append((disease1, disease2, rate))
        
        pairs.sort(key=lambda x: x[2], reverse=True)
        for i, (d1, d2, rate) in enumerate(pairs[:5], 1):
            print(f"  {i}. {d1} + {d2}: {rate:.2f}%")
        
        # Statistical test: Binomial proportion test
        print(f"\n{'─'*80}")
        print("Statistical Test: Binomial Proportion Test")
        print(f"{'─'*80}")
        
        threshold = 30.0
        
        # Calculate z-score for proportion test
        p0 = threshold / 100
        p_hat = patients_with_multiple / total_with_disease
        
        z_score = (p_hat - p0) / np.sqrt(p0 * (1 - p0) / total_with_disease)
        p_value = 1 - stats.norm.cdf(z_score)  # One-tailed test
        
        print(f"\nTest: One-sample proportion z-test")
        print(f"  Null hypothesis: p = {threshold}%")
        print(f"  Alternative: p > {threshold}%")
        print(f"  Observed rate: {cooccurrence_rate:.2f}%")
        print(f"  Z-score: {z_score:.4f}")
        print(f"  P-value: {p_value:.6f}")
        
        # Interpretation
        print(f"\n{'─'*80}")
        print("Interpretation:")
        print(f"{'─'*80}")
        
        if cooccurrence_rate > threshold and p_value < 0.05:
            conclusion = "SUPPORTED"
            print(f"✓ REJECT H1 (Support H0)")
            print(f"  Lung diseases DO exhibit high co-occurrence rates")
            print(f"  The observed rate ({cooccurrence_rate:.2f}%) is significantly > {threshold}%")
        elif cooccurrence_rate <= threshold:
            conclusion = "REJECTED"
            print(f"✓ REJECT H0 (Support H1)")
            print(f"  Lung diseases do NOT exhibit high co-occurrence rates")
            print(f"  The observed rate ({cooccurrence_rate:.2f}%) is ≤ {threshold}%")
        else:
            conclusion = "INCONCLUSIVE"
            print(f"✗ FAIL TO REJECT H0")
            print(f"  Rate is > {threshold}%, but difference is not statistically significant")
        
        print(f"  Evidence: p-value = {p_value:.6f} {'<' if p_value < 0.05 else '>'} 0.05")
        
        # Visualization
        self._visualize_hypothesis_2(cooccurrence_rate, disease_dist,
                                     cooccurrence_matrix, pairs[:10],
                                     p_value, threshold, conclusion)
        
        # Store results
        self.results['hypothesis_2'] = {
            'conclusion': conclusion,
            'p_value': p_value,
            'cooccurrence_rate': cooccurrence_rate,
            'threshold': threshold,
            'patients_with_multiple': int(patients_with_multiple)
        }
        
        print("\n" + "="*80 + "\n")
    
    def _visualize_hypothesis_2(self, cooccurrence_rate, disease_dist,
                                cooccurrence_matrix, top_pairs, p_value,
                                threshold, conclusion):
        """Create visualizations for Hypothesis 2."""
        
        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
        
        # Plot 1: Co-occurrence rate gauge
        ax1 = fig.add_subplot(gs[0, 0])
        
        color = '#2ecc71' if cooccurrence_rate > threshold else '#e74c3c'
        ax1.barh([0], [cooccurrence_rate], height=0.5, color=color, alpha=0.7)
        ax1.axvline(threshold, color='red', linestyle='--', linewidth=2,
                   label=f'Threshold ({threshold}%)')
        ax1.set_xlim(0, 100)
        ax1.set_ylim(-0.5, 0.5)
        ax1.set_xlabel('Co-occurrence Rate (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Overall Co-occurrence Rate', fontsize=14, fontweight='bold')
        ax1.set_yticks([])
        ax1.text(cooccurrence_rate, 0, f'{cooccurrence_rate:.1f}%',
                ha='center', va='center', fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Disease count distribution
        ax2 = fig.add_subplot(gs[0, 1:])
        
        counts = list(disease_dist.index)
        freqs = list(disease_dist.values)
        colors_bar = plt.cm.viridis(np.linspace(0, 1, len(counts)))
        
        bars = ax2.bar(counts, freqs, color=colors_bar, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Number of Diseases', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Number of Patients', fontsize=12, fontweight='bold')
        ax2.set_title('Distribution of Disease Count per Patient', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, freq in zip(bars, freqs):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{freq:,}', ha='center', va='bottom', fontsize=9)
        
        # Plot 3: Co-occurrence heatmap
        ax3 = fig.add_subplot(gs[1:, :])
        
        sns.heatmap(cooccurrence_matrix.astype(float), annot=True, fmt='.1f',
                   cmap='YlOrRd', cbar_kws={'label': 'Co-occurrence Rate (%)'},
                   linewidths=0.5, ax=ax3, vmin=0, vmax=100)
        
        ax3.set_title('Pairwise Disease Co-occurrence Matrix\n'
                     '(% of patients with Disease A who also have Disease B)',
                     fontsize=14, fontweight='bold', pad=20)
        ax3.set_xlabel('Disease B', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Disease A', fontsize=12, fontweight='bold')
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        plt.setp(ax3.get_yticklabels(), rotation=0)
        
        plt.suptitle('HYPOTHESIS 2: Disease Co-occurrence Analysis',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.savefig(f'{self.output_folder}/hypothesis_2_cooccurrence.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Second figure: Top pairs and summary
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        if top_pairs:
            pairs_names = [f"{d1[:12]}+\n{d2[:12]}" for d1, d2, _ in top_pairs]
            pairs_rates = [rate for _, _, rate in top_pairs]
            
            bars = axes[0].barh(range(len(pairs_names)), pairs_rates,
                               color=plt.cm.Reds(np.linspace(0.4, 0.9, len(pairs_names))))
            axes[0].set_yticks(range(len(pairs_names)))
            axes[0].set_yticklabels(pairs_names, fontsize=9)
            axes[0].set_xlabel('Co-occurrence Rate (%)', fontsize=12, fontweight='bold')
            axes[0].set_title('Top Disease Pairs by Co-occurrence',
                             fontsize=14, fontweight='bold')
            axes[0].invert_yaxis()
            axes[0].grid(True, alpha=0.3, axis='x')
            
            for i, (bar, rate) in enumerate(zip(bars, pairs_rates)):
                width = bar.get_width()
                axes[0].text(width + 1, i, f'{rate:.1f}%',
                            ha='left', va='center', fontsize=9, fontweight='bold')
        
        # Statistical summary
        axes[1].axis('off')
        
        summary_text = f"""
HYPOTHESIS 2: STATISTICAL SUMMARY

Test: One-Sample Proportion Z-Test
Significance Level: α = 0.05
Threshold: {threshold}% (high co-occurrence)

Results:
• Observed co-occurrence: {cooccurrence_rate:.2f}%
• P-value: {p_value:.6f}
• Conclusion: {conclusion}

Distribution:
• Single disease: {disease_dist.get(1, 0):,} patients
• Multiple diseases: {sum(disease_dist.get(i, 0) for i in range(2, 10)):,} patients

{'✓ H0 SUPPORTED' if conclusion == 'SUPPORTED' else '✗ H0 REJECTED' if conclusion == 'REJECTED' else '? INCONCLUSIVE'}
Lung diseases {'DO' if conclusion == 'SUPPORTED' else 'DO NOT'}
exhibit high co-occurrence rates
        """
        
        axes[1].text(0.1, 0.5, summary_text, fontsize=11,
                    verticalalignment='center', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/hypothesis_2_top_pairs.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Visualizations saved:")
        print(f"  - hypothesis_2_cooccurrence.png")
        print(f"  - hypothesis_2_top_pairs.png")
    
    # =========================================================================
    # HYPOTHESIS 3: AGE AND DISEASE SEVERITY
    # =========================================================================
    def hypothesis_3_age_disease_severity(self):
        """
        HYPOTHESIS 3: Age and Disease Severity
        H0: Older patients (age > 50) have more diseases (higher severity)
        H1: Age does NOT significantly affect disease severity
        """
        print("="*80)
        print("HYPOTHESIS 3: AGE AND DISEASE SEVERITY")
        print("="*80 + "\n")
        
        print("Research Question:")
        print("  Do older patients present with more severe disease manifestations?")
        print("\nHypotheses:")
        print("  H0: Older patients (age > 50) have MORE diseases per patient")
        print("  H1: Age does NOT significantly affect disease count")
        print("\nSignificance Level: α = 0.05")
        
        # Separate into age groups
        age_threshold = 50
        older = self.df[self.df['patient_age'] > age_threshold]['disease_count']
        younger = self.df[self.df['patient_age'] <= age_threshold]['disease_count']
        
        print(f"\n{'─'*80}")
        print("Descriptive Statistics:")
        print(f"{'─'*80}")
        
        print(f"\nYounger Patients (≤{age_threshold}):")
        print(f"  Count: {len(younger):,}")
        print(f"  Mean diseases: {younger.mean():.2f}")
        print(f"  Median diseases: {younger.median():.1f}")
        print(f"  Std dev: {younger.std():.2f}")
        
        print(f"\nOlder Patients (>{age_threshold}):")
        print(f"  Count: {len(older):,}")
        print(f"  Mean diseases: {older.mean():.2f}")
        print(f"  Median diseases: {older.median():.1f}")
        print(f"  Std dev: {older.std():.2f}")
        
        print(f"\nDifference in means: {abs(older.mean() - younger.mean()):.2f}")
        
        # Mann-Whitney U test (non-parametric)
        print(f"\n{'─'*80}")
        print("Statistical Test: Mann-Whitney U Test")
        print(f"{'─'*80}")
        
        statistic, p_value = mannwhitneyu(older, younger, alternative='greater')
        
        print(f"\nTest Results:")
        print(f"  U-statistic: {statistic:.4f}")
        print(f"  P-value: {p_value:.6f}")
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((older.std()**2 + younger.std()**2) / 2)
        cohens_d = (older.mean() - younger.mean()) / pooled_std if pooled_std > 0 else 0
        print(f"  Cohen's d (effect size): {cohens_d:.4f}")
        
        # Interpretation
        print(f"\n{'─'*80}")
        print("Interpretation:")
        print(f"{'─'*80}")
        
        if p_value < 0.05:
            if older.mean() > younger.mean():
                conclusion = "SUPPORTED"
                print(f"✓ REJECT H1 (Support H0)")
                print(f"  Older patients DO have significantly more diseases")
            else:
                conclusion = "REJECTED"
                print(f"✓ REJECT H0 (Support H1)")
                print(f"  Age does NOT significantly increase disease count")
        else:
            conclusion = "INCONCLUSIVE"
            print(f"✗ FAIL TO REJECT H0")
            print(f"  Insufficient evidence for age effect on disease severity")
        
        print(f"  Evidence: p-value = {p_value:.6f} {'<' if p_value < 0.05 else '>'} 0.05")
        
        if abs(cohens_d) < 0.2:
            effect = "negligible"
        elif abs(cohens_d) < 0.5:
            effect = "small"
        elif abs(cohens_d) < 0.8:
            effect = "medium"
        else:
            effect = "large"
        print(f"  Effect size: {effect}")
        
        # Visualization
        self._visualize_hypothesis_3(older, younger, age_threshold,
                                     p_value, cohens_d, conclusion)
        
        # Store results
        self.results['hypothesis_3'] = {
            'conclusion': conclusion,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'older_mean': older.mean(),
            'younger_mean': younger.mean()
        }
        
        print("\n" + "="*80 + "\n")
    
    def _visualize_hypothesis_3(self, older, younger, threshold, p_value,
                                cohens_d, conclusion):
        """Create visualizations for Hypothesis 3."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Box plots
        data_to_plot = [younger, older]
        bp = axes[0, 0].boxplot(data_to_plot, labels=[f'≤{threshold}', f'>{threshold}'],
                               patch_artist=True)
        
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[0, 0].set_xlabel('Age Group', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Number of Diseases', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Disease Count by Age Group', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Violin plots
        parts = axes[0, 1].violinplot([younger.values, older.values], positions=[0, 1],
                                     widths=0.7, showmeans=True, showmedians=True)
        
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
        
        axes[0, 1].set_xticks([0, 1])
        axes[0, 1].set_xticklabels([f'≤{threshold}', f'>{threshold}'])
        axes[0, 1].set_xlabel('Age Group', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Number of Diseases', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Disease Distribution by Age', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Mean comparison bar
        means = [younger.mean(), older.mean()]
        stds = [younger.std(), older.std()]
        x_pos = [0, 1]
        
        bars = axes[1, 0].bar(x_pos, means, yerr=stds, capsize=5,
                             color=colors, alpha=0.7, edgecolor='black')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels([f'≤{threshold}', f'>{threshold}'])
        axes[1, 0].set_xlabel('Age Group', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Mean Disease Count', fontsize=12, fontweight='bold')
        axes[1, 0].set_title('Mean Disease Count by Age (with Std Dev)',
                            fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                          f'{mean:.2f}', ha='center', va='bottom',
                          fontsize=11, fontweight='bold')
        
        # Plot 4: Statistical summary
        axes[1, 1].axis('off')
        
        summary_text = f"""
HYPOTHESIS 3: STATISTICAL SUMMARY

Test: Mann-Whitney U Test
Significance Level: α = 0.05

Results:
• P-value: {p_value:.6f}
• Cohen's d: {cohens_d:.4f}
• Conclusion: {conclusion}

Younger (≤{threshold}): {younger.mean():.2f} diseases/patient
Older (>{threshold}): {older.mean():.2f} diseases/patient
Difference: {abs(older.mean() - younger.mean()):.2f}

{'✓ H0 SUPPORTED' if conclusion == 'SUPPORTED' else '✗ H0 REJECTED' if conclusion == 'REJECTED' else '? INCONCLUSIVE'}
Older patients {'DO' if conclusion == 'SUPPORTED' else 'DO NOT'}
have significantly more diseases
        """
        
        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11,
                       verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
        
        plt.suptitle('HYPOTHESIS 3: Age and Disease Severity Analysis',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/hypothesis_3_age_severity.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Visualization saved: hypothesis_3_age_severity.png")
    
    # =========================================================================
    # HYPOTHESIS 4: VIEW POSITION AND DISEASE DETECTION
    # =========================================================================
    def hypothesis_4_view_position_findings(self):
        """
        HYPOTHESIS 4: View Position and Disease Detection
        H0: PA (Posteroanterior) view detects more diseases than AP view
        H1: View position does NOT significantly affect disease detection rate
        """
        print("="*80)
        print("HYPOTHESIS 4: VIEW POSITION AND DISEASE DETECTION")
        print("="*80 + "\n")
        
        print("Research Question:")
        print("  Does X-ray view position affect disease detection rates?")
        print("\nHypotheses:")
        print("  H0: PA view detects MORE diseases than AP view")
        print("  H1: View position does NOT significantly affect detection")
        print("\nSignificance Level: α = 0.05")
        
        # Check if view_position column exists
        if 'view_position' not in self.df.columns:
            print("\n⚠ view_position column not found in dataset")
            self.results['hypothesis_4'] = {'conclusion': 'COLUMN_NOT_FOUND', 'p_value': 1.0}
            print("\n" + "="*80 + "\n")
            return
        
        # Analyze by view position
        view_stats = self.df.groupby('view_position').agg({
            'disease_count': ['count', 'sum', 'mean', 'std']
        }).round(2)
        
        print(f"\n{'─'*80}")
        print("Descriptive Statistics by View Position:")
        print(f"{'─'*80}\n")
        print(view_stats)
        
        # Focus on PA vs AP
        pa_data = self.df[self.df['view_position'] == 'PA']['disease_count']
        ap_data = self.df[self.df['view_position'] == 'AP']['disease_count']
        
        if len(pa_data) == 0 or len(ap_data) == 0:
            print("\n⚠ Insufficient data for PA/AP comparison")
            self.results['hypothesis_4'] = {'conclusion': 'INSUFFICIENT_DATA', 'p_value': 1.0}
            print("\n" + "="*80 + "\n")
            return
        
        print(f"\n\nPA View:")
        print(f"  Total scans: {len(pa_data):,}")
        print(f"  Mean diseases: {pa_data.mean():.2f}")
        print(f"  Scans with disease: {(pa_data > 0).sum():,} ({(pa_data > 0).sum()/len(pa_data)*100:.1f}%)")
        
        print(f"\nAP View:")
        print(f"  Total scans: {len(ap_data):,}")
        print(f"  Mean diseases: {ap_data.mean():.2f}")
        print(f"  Scans with disease: {(ap_data > 0).sum():,} ({(ap_data > 0).sum()/len(ap_data)*100:.1f}%)")
        
        # Statistical test
        print(f"\n{'─'*80}")
        print("Statistical Test: Mann-Whitney U Test")
        print(f"{'─'*80}")
        
        statistic, p_value = mannwhitneyu(pa_data, ap_data, alternative='greater')
        
        print(f"\nTest Results:")
        print(f"  U-statistic: {statistic:.4f}")
        print(f"  P-value: {p_value:.6f}")
        
        # Effect size
        pooled_std = np.sqrt((pa_data.std()**2 + ap_data.std()**2) / 2)
        cohens_d = (pa_data.mean() - ap_data.mean()) / pooled_std if pooled_std > 0 else 0
        print(f"  Cohen's d: {cohens_d:.4f}")
        
        # Interpretation
        print(f"\n{'─'*80}")
        print("Interpretation:")
        print(f"{'─'*80}")
        
        if p_value < 0.05:
            if pa_data.mean() > ap_data.mean():
                conclusion = "SUPPORTED"
                print(f"✓ REJECT H1 (Support H0)")
                print(f"  PA view DOES detect significantly more diseases")
            else:
                conclusion = "REJECTED"
                print(f"✓ REJECT H0 (Support H1)")
                print(f"  View position does NOT significantly affect detection")
        else:
            conclusion = "INCONCLUSIVE"
            print(f"✗ FAIL TO REJECT H0")
            print(f"  Insufficient evidence for view position effect")
        
        print(f"  Evidence: p-value = {p_value:.6f} {'<' if p_value < 0.05 else '>'} 0.05")
        
        # Visualization
        self._visualize_hypothesis_4(view_stats, pa_data, ap_data,
                                     p_value, cohens_d, conclusion)
        
        # Store results
        self.results['hypothesis_4'] = {
            'conclusion': conclusion,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'pa_mean': pa_data.mean(),
            'ap_mean': ap_data.mean()
        }
        
        print("\n" + "="*80 + "\n")
    
    def _visualize_hypothesis_4(self, view_stats, pa_data, ap_data,
                                p_value, cohens_d, conclusion):
        """Create visualizations for Hypothesis 4."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Mean disease count by view
        view_positions = view_stats.index.tolist()
        mean_diseases = view_stats[('disease_count', 'mean')].values
        
        bars = axes[0, 0].bar(range(len(view_positions)), mean_diseases,
                             color=plt.cm.Set3(np.linspace(0, 1, len(view_positions))),
                             alpha=0.7, edgecolor='black')
        axes[0, 0].set_xticks(range(len(view_positions)))
        axes[0, 0].set_xticklabels(view_positions)
        axes[0, 0].set_ylabel('Mean Disease Count', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Average Diseases by View Position',
                            fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        for bar, mean in zip(bars, mean_diseases):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{mean:.2f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 2: Detection rate by view
        detection_rates = []
        for view in view_positions:
            view_df = self.df[self.df['view_position'] == view]
            rate = (view_df['disease_count'] > 0).sum() / len(view_df) * 100 if len(view_df) > 0 else 0
            detection_rates.append(rate)
        
        bars = axes[0, 1].bar(range(len(view_positions)), detection_rates,
                             color=plt.cm.Set2(np.linspace(0, 1, len(view_positions))),
                             alpha=0.7, edgecolor='black')
        axes[0, 1].set_xticks(range(len(view_positions)))
        axes[0, 1].set_xticklabels(view_positions)
        axes[0, 1].set_ylabel('Detection Rate (%)', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Disease Detection Rate by View Position',
                            fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        for bar, rate in zip(bars, detection_rates):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{rate:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # Plot 3: PA vs AP box plot
        data_to_plot = [pa_data, ap_data]
        bp = axes[1, 0].boxplot(data_to_plot, labels=['PA', 'AP'],
                               patch_artist=True)
        
        colors = ['skyblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[1, 0].set_ylabel('Number of Diseases', fontsize=12, fontweight='bold')
        axes[1, 0].set_title('PA vs AP: Disease Count Comparison',
                            fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Statistical summary
        axes[1, 1].axis('off')
        
        summary_text = f"""
HYPOTHESIS 4: STATISTICAL SUMMARY

Test: Mann-Whitney U Test
Significance Level: α = 0.05

Results:
• P-value: {p_value:.6f}
• Cohen's d: {cohens_d:.4f}
• Conclusion: {conclusion}

PA View: {pa_data.mean():.2f} diseases/scan
AP View: {ap_data.mean():.2f} diseases/scan
Difference: {abs(pa_data.mean() - ap_data.mean()):.2f}

{'✓ H0 SUPPORTED' if conclusion == 'SUPPORTED' else '✗ H0 REJECTED' if conclusion == 'REJECTED' else '? INCONCLUSIVE'}
PA view {'DOES' if conclusion == 'SUPPORTED' else 'DOES NOT'}
detect significantly more diseases
        """
        
        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11,
                       verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        
        plt.suptitle('HYPOTHESIS 4: View Position and Disease Detection Analysis',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/hypothesis_4_view_position.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Visualization saved: hypothesis_4_view_position.png")
    
    # =========================================================================
    # REPORT GENERATION
    # =========================================================================
    def generate_comprehensive_report(self):
        """Generate comprehensive hypothesis testing report."""
        
        print("="*80)
        print("GENERATING COMPREHENSIVE REPORT")
        print("="*80 + "\n")
        
        # Text report
        report_file = f'{self.output_folder}/hypothesis_testing_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(" "*15 + "COMPREHENSIVE HYPOTHESIS TESTING REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset: {self.csv_path}\n\n")
            
            f.write("="*80 + "\n")
            f.write("EXECUTIVE SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            for hyp_name, results in self.results.items():
                f.write(f"{hyp_name.replace('_', ' ').title()}:\n")
                f.write(f"   Conclusion: {results.get('conclusion', 'N/A')}\n")
                f.write(f"   P-value: {results.get('p_value', 'N/A')}\n\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("DETAILED RESULTS\n")
            f.write("="*80 + "\n\n")
            
            for hyp_name, results in self.results.items():
                f.write(f"\n{hyp_name.replace('_', ' ').upper()}\n")
                f.write("-"*80 + "\n")
                for key, value in results.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.6f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"✓ Report saved: {report_file}")
        
        # Markdown report
        md_file = f'{self.output_folder}/hypothesis_testing_report.md'
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write("# Comprehensive Hypothesis Testing Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
            f.write(f"**Dataset:** {self.csv_path}  \n\n")
            f.write("---\n\n")
            
            f.write("## Executive Summary\n\n")
            f.write("| Hypothesis | Conclusion | P-value |\n")
            f.write("|------------|------------|----------|\n")
            
            for hyp_name, results in self.results.items():
                hyp_display = hyp_name.replace('_', ' ').title()
                p_val = results.get('p_value', 'N/A')
                p_str = f"{p_val:.6f}" if isinstance(p_val, float) else str(p_val)
                f.write(f"| {hyp_display} | {results.get('conclusion', 'N/A')} | {p_str} |\n")
            
            f.write("\n---\n\n")
            f.write("## Detailed Results\n\n")
            
            for hyp_name, results in self.results.items():
                f.write(f"### {hyp_name.replace('_', ' ').title()}\n\n")
                for key, value in results.items():
                    if isinstance(value, float):
                        f.write(f"- **{key}:** {value:.6f}\n")
                    else:
                        f.write(f"- **{key}:** {value}\n")
                f.write("\n")
            
            f.write(f"\n*Report generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')}*\n")
        
        print(f"✓ Markdown report saved: {md_file}\n")
        
        print("="*80)
        print("✅ ALL HYPOTHESIS TESTING COMPLETED")
        print("="*80 + "\n")
    
    def run_all_tests(self):
        """Run all hypothesis tests."""
        self.load_and_prepare_data()
        self.hypothesis_1_gender_disease_prevalence()
        self.hypothesis_2_disease_cooccurrence()
        self.hypothesis_3_age_disease_severity()
        self.hypothesis_4_view_position_findings()
        self.generate_comprehensive_report()
        
        return self.results


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Configuration - use synchronized CSV
    CSV_PATH = 'd:/Medicostream/Image_csv_sync_Output/final_synced_data.csv'
    OUTPUT_FOLDER = 'd:/Medicostream/hypothesis_outputs'
    
    # Run hypothesis testing
    try:
        tester = HypothesisTester(CSV_PATH, OUTPUT_FOLDER)
        results = tester.run_all_tests()
        
        print("\n📊 Generated Outputs:")
        print("  Visualizations:")
        print("    • hypothesis_1_gender_disease.png")
        print("    • hypothesis_2_cooccurrence.png")
        print("    • hypothesis_2_top_pairs.png")
        print("    • hypothesis_3_age_severity.png")
        print("    • hypothesis_4_view_position.png")
        print("\n  Reports:")
        print("    • hypothesis_testing_report.txt")
        print("    • hypothesis_testing_report.md")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()