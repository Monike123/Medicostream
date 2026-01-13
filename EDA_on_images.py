"""
COMPREHENSIVE EXPLORATORY DATA ANALYSIS ON X-RAY IMAGES
=========================================================
This script performs rigorous, in-depth EDA on medical X-ray images.

Analysis Categories:
1. Dataset Sanity Checks (metadata, dimensions, class balance)
2. Visual Inspection (sample grids per class)
3. Pixel Intensity Distribution Analysis
4. Contrast and Dynamic Range Exploration
5. Spatial Statistics (mean/variance images)
6. Edge and Texture Analysis
7. Region of Interest Exploration
8. Dimensionality Reduction (PCA, t-SNE)
9. Augmentation Stress Testing
10. Cross-Source/Class Bias Analysis

Author: Medicostream Pipeline
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
from datetime import datetime
from collections import Counter
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# Optional imports with fallbacks
try:
    from scipy import ndimage, stats
    from scipy.ndimage import sobel, laplace
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available, some analyses will be skipped")

try:
    from skimage import exposure, feature, filters
    from skimage.feature import local_binary_pattern
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("Warning: scikit-image not available, some analyses will be skipped")

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available, dimensionality reduction will be skipped")


class XRayImageEDA:
    """
    Comprehensive EDA for X-Ray medical images.
    
    Performs rigorous analysis to understand dataset characteristics,
    detect biases, and identify potential shortcut learning signals.
    """
    
    def __init__(self, image_folder, csv_path, output_folder, 
                 image_col='image_index', label_col='finding_labels',
                 sample_size=500, random_state=42):
        """
        Initialize the Image EDA analyzer.
        
        Parameters:
        -----------
        image_folder : str
            Path to folder containing image files
        csv_path : str
            Path to synchronized CSV with labels
        output_folder : str
            Path to save EDA outputs
        image_col : str
            Column name for image filenames
        label_col : str
            Column name for diagnosis labels
        sample_size : int
            Number of images to sample for intensive analyses
        random_state : int
            Random seed for reproducibility
        """
        self.image_folder = image_folder
        self.csv_path = csv_path
        self.output_folder = output_folder
        self.image_col = image_col
        self.label_col = label_col
        self.sample_size = sample_size
        self.random_state = random_state
        
        # Create output folder
        os.makedirs(output_folder, exist_ok=True)
        
        # Load data
        self.df = None
        self.image_files = []
        self.label_map = {}
        self.stats = {}
        
        np.random.seed(random_state)
        
    def _print_header(self, title, char='=', width=80):
        """Print formatted section header."""
        print(f"\n{char*width}")
        print(f"{title}")
        print(f"{char*width}\n")
        
    def _load_image(self, img_path, normalize=True):
        """Load and optionally normalize an image."""
        try:
            img = mpimg.imread(img_path)
            if len(img.shape) == 3:
                img = np.mean(img, axis=2)  # Convert to grayscale
            if normalize and img.max() > 1:
                img = img / 255.0
            return img
        except Exception as e:
            return None
            
    def run_full_eda(self):
        """Execute the complete EDA pipeline."""
        print("\n" + "#"*80)
        print("# COMPREHENSIVE X-RAY IMAGE EXPLORATORY DATA ANALYSIS")
        print(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("#"*80)
        
        # Section 1: Dataset Sanity Checks
        self._section_1_sanity_checks()
        
        # Section 2: Visual Inspection
        self._section_2_visual_inspection()
        
        # Section 3: Pixel Intensity Analysis
        self._section_3_intensity_analysis()
        
        # Section 4: Contrast and Dynamic Range
        self._section_4_contrast_analysis()
        
        # Section 5: Spatial Statistics
        self._section_5_spatial_statistics()
        
        # Section 5b: Normal vs Abnormal Spatial Comparison
        self._section_5b_normal_vs_abnormal_spatial()
        
        # Section 6: Edge and Texture Analysis
        self._section_6_edge_texture_analysis()
        
        # Section 7: Per-Class Comparison
        self._section_7_class_comparison()
        
        # Section 8: Dimensionality Reduction
        self._section_8_dimensionality_reduction()
        
        # Section 8b: Comprehensive Normal vs Abnormal Comparison
        self._section_8b_comprehensive_normal_abnormal()
        
        # Section 9: Generate Report
        self._section_9_generate_report()
        
        print("\n" + "="*80)
        print("✅ IMAGE EDA COMPLETED SUCCESSFULLY")
        print(f"All outputs saved in: {self.output_folder}/")
        print("="*80 + "\n")
        
        return self.stats
    
    # =========================================================================
    # SECTION 1: DATASET SANITY CHECKS
    # =========================================================================
    def _section_1_sanity_checks(self):
        """Verify dataset integrity and metadata."""
        self._print_header("SECTION 1: DATASET SANITY CHECKS")
        
        # Load CSV
        print("Loading dataset metadata...")
        self.df = pd.read_csv(self.csv_path)
        print(f"  ✓ Loaded CSV: {len(self.df):,} records")
        
        # Get image files
        self.image_files = [f for f in os.listdir(self.image_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  ✓ Found {len(self.image_files):,} image files")
        
        # 1.1 Class Distribution
        print("\n  [1.1] Class Distribution Analysis:")
        if self.label_col in self.df.columns:
            # Handle multi-label
            all_labels = []
            for labels in self.df[self.label_col]:
                if pd.notna(labels):
                    all_labels.extend(str(labels).split('|'))
            
            label_counts = Counter(all_labels)
            self.stats['class_counts'] = dict(label_counts)
            
            print(f"    Total unique classes: {len(label_counts)}")
            print(f"    Top 10 classes:")
            for label, count in label_counts.most_common(10):
                pct = count / len(self.df) * 100
                print(f"      {label}: {count:,} ({pct:.1f}%)")
            
            # Class imbalance ratio
            counts = list(label_counts.values())
            imbalance_ratio = max(counts) / min(counts) if min(counts) > 0 else float('inf')
            print(f"\n    Class Imbalance Ratio (max/min): {imbalance_ratio:.2f}")
            self.stats['imbalance_ratio'] = imbalance_ratio
            
            # Create class distribution plot
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # Bar chart
            top_labels = dict(label_counts.most_common(15))
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_labels)))
            axes[0].barh(list(top_labels.keys()), list(top_labels.values()), color=colors)
            axes[0].set_xlabel('Count')
            axes[0].set_title('Class Distribution (Top 15)', fontweight='bold')
            axes[0].invert_yaxis()
            
            # Pie chart for normal vs abnormal
            if 'No Finding' in label_counts:
                normal = label_counts['No Finding']
                abnormal = len(self.df) - normal
                axes[1].pie([normal, abnormal], labels=['Normal', 'Abnormal'],
                           autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                           explode=[0.05, 0.05])
                axes[1].set_title('Normal vs Abnormal', fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(f'{self.output_folder}/01_class_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved: 01_class_distribution.png")
        
        # 1.2 Image Dimensions Analysis
        print("\n  [1.2] Image Dimensions Analysis:")
        sample_images = np.random.choice(self.image_files, min(100, len(self.image_files)), replace=False)
        
        dimensions = []
        aspect_ratios = []
        bit_depths = []
        
        for img_name in sample_images:
            img_path = os.path.join(self.image_folder, img_name)
            try:
                img = mpimg.imread(img_path)
                h, w = img.shape[:2]
                dimensions.append((w, h))
                aspect_ratios.append(w / h if h > 0 else 1)
                
                # Bit depth estimation
                if img.dtype == np.uint8:
                    bit_depths.append(8)
                elif img.dtype == np.uint16:
                    bit_depths.append(16)
                else:
                    bit_depths.append(8)  # Assume 8-bit for float
            except:
                continue
        
        if dimensions:
            widths, heights = zip(*dimensions)
            self.stats['dimensions'] = {
                'width_range': (min(widths), max(widths)),
                'height_range': (min(heights), max(heights)),
                'aspect_ratio_mean': np.mean(aspect_ratios),
                'aspect_ratio_std': np.std(aspect_ratios),
                'unique_dimensions': len(set(dimensions))
            }
            
            print(f"    Width range: {min(widths)} - {max(widths)} pixels")
            print(f"    Height range: {min(heights)} - {max(heights)} pixels")
            print(f"    Unique dimensions: {len(set(dimensions))}")
            print(f"    Aspect ratio: {np.mean(aspect_ratios):.3f} ± {np.std(aspect_ratios):.3f}")
            print(f"    Bit depth: {Counter(bit_depths).most_common(1)[0][0]}-bit (majority)")
            
            if len(set(dimensions)) > 1:
                print("    ⚠ WARNING: Mixed resolutions detected - may require resizing!")
            
            # Dimensions scatter plot
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            axes[0].scatter(widths, heights, alpha=0.6, c='blue', edgecolors='black')
            axes[0].set_xlabel('Width (pixels)')
            axes[0].set_ylabel('Height (pixels)')
            axes[0].set_title('Image Dimensions Distribution', fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].hist(aspect_ratios, bins=20, color='teal', edgecolor='black', alpha=0.7)
            axes[1].axvline(1.0, color='red', linestyle='--', label='Square (1:1)')
            axes[1].set_xlabel('Aspect Ratio (W/H)')
            axes[1].set_ylabel('Count')
            axes[1].set_title('Aspect Ratio Distribution', fontweight='bold')
            axes[1].legend()
            
            plt.tight_layout()
            plt.savefig(f'{self.output_folder}/02_dimensions_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved: 02_dimensions_analysis.png")
    
    # =========================================================================
    # SECTION 2: VISUAL INSPECTION
    # =========================================================================
    def _section_2_visual_inspection(self):
        """Generate sample image grids for visual inspection."""
        self._print_header("SECTION 2: VISUAL INSPECTION (Sample Grids)")
        
        if self.label_col not in self.df.columns:
            print("  ⚠ Label column not found, skipping per-class visualization")
            return
        
        # Get single-label images for cleaner visualization
        single_label_df = self.df[self.df[self.label_col].apply(lambda x: '|' not in str(x))]
        top_classes = single_label_df[self.label_col].value_counts().head(9).index.tolist()
        
        print(f"  Creating sample grids for top {len(top_classes)} classes...")
        
        # 3x3 grid of classes, 2x2 samples each = comprehensive view
        fig, axes = plt.subplots(3, 3, figsize=(18, 18))
        axes = axes.flatten()
        
        for idx, label in enumerate(top_classes):
            if idx >= 9:
                break
            
            class_images = single_label_df[single_label_df[self.label_col] == label]
            if len(class_images) > 0:
                sample = class_images.sample(1)
                img_name = sample[self.image_col].values[0]
                img_path = os.path.join(self.image_folder, img_name)
                
                try:
                    img = self._load_image(img_path, normalize=True)
                    if img is not None:
                        axes[idx].imshow(img, cmap='gray')
                        display_label = label[:30] + '...' if len(label) > 30 else label
                        axes[idx].set_title(f'{display_label}\n({img_name})', fontsize=10, fontweight='bold')
                    else:
                        axes[idx].text(0.5, 0.5, 'Load Error', ha='center', va='center')
                except:
                    axes[idx].text(0.5, 0.5, 'Error', ha='center', va='center')
            
            axes[idx].axis('off')
        
        # Hide unused axes
        for idx in range(len(top_classes), 9):
            axes[idx].set_visible(False)
        
        plt.suptitle('Sample X-Ray Images per Diagnostic Class\n(Visual Inspection for Label Noise & Artifacts)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/03_visual_samples.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 03_visual_samples.png")
        
        # Create multi-sample grid for Normal vs Abnormal
        print("  Creating Normal vs Abnormal comparison grid...")
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        
        # Normal samples (top row)
        normal_df = single_label_df[single_label_df[self.label_col] == 'No Finding']
        if len(normal_df) > 0:
            for i, (_, row) in enumerate(normal_df.sample(min(5, len(normal_df))).iterrows()):
                if i >= 5:
                    break
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    axes[0, i].imshow(img, cmap='gray')
                    axes[0, i].set_title(f'Normal\n{row[self.image_col][:15]}...', fontsize=9)
                axes[0, i].axis('off')
        
        # Abnormal samples (bottom row)
        abnormal_df = single_label_df[single_label_df[self.label_col] != 'No Finding']
        if len(abnormal_df) > 0:
            for i, (_, row) in enumerate(abnormal_df.sample(min(5, len(abnormal_df))).iterrows()):
                if i >= 5:
                    break
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    axes[1, i].imshow(img, cmap='gray')
                    label_short = row[self.label_col][:12] if len(row[self.label_col]) > 12 else row[self.label_col]
                    axes[1, i].set_title(f'{label_short}\n{row[self.image_col][:15]}...', fontsize=9)
                axes[1, i].axis('off')
        
        plt.suptitle('Normal (Top) vs Abnormal (Bottom) X-Ray Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/04_normal_vs_abnormal_samples.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 04_normal_vs_abnormal_samples.png")

    # =========================================================================
    # SECTION 3: PIXEL INTENSITY ANALYSIS
    # =========================================================================
    def _section_3_intensity_analysis(self):
        """Analyze pixel intensity distributions."""
        self._print_header("SECTION 3: PIXEL INTENSITY DISTRIBUTION ANALYSIS")
        
        print("  Sampling images for intensity analysis...")
        sample_files = np.random.choice(self.image_files, min(self.sample_size, len(self.image_files)), replace=False)
        
        all_intensities = []
        image_means = []
        image_stds = []
        image_skews = []
        saturated_pcts = []
        dark_pcts = []
        
        for img_name in sample_files:
            img_path = os.path.join(self.image_folder, img_name)
            img = self._load_image(img_path)
            if img is not None:
                flat = img.flatten()
                all_intensities.extend(np.random.choice(flat, min(1000, len(flat)), replace=False))
                image_means.append(np.mean(img))
                image_stds.append(np.std(img))
                if SCIPY_AVAILABLE:
                    image_skews.append(stats.skew(flat))
                saturated_pcts.append(np.mean(flat > 0.95) * 100)
                dark_pcts.append(np.mean(flat < 0.05) * 100)
        
        all_intensities = np.array(all_intensities)
        
        self.stats['intensity'] = {
            'global_mean': np.mean(all_intensities),
            'global_std': np.std(all_intensities),
            'image_mean_avg': np.mean(image_means),
            'image_mean_std': np.std(image_means),
            'saturated_pct': np.mean(saturated_pcts),
            'dark_pct': np.mean(dark_pcts)
        }
        
        print(f"  Global pixel intensity: {np.mean(all_intensities):.4f} ± {np.std(all_intensities):.4f}")
        print(f"  Per-image mean: {np.mean(image_means):.4f} ± {np.std(image_means):.4f}")
        print(f"  Average saturated pixels (>95%): {np.mean(saturated_pcts):.2f}%")
        print(f"  Average dark pixels (<5%): {np.mean(dark_pcts):.2f}%")
        
        if np.mean(saturated_pcts) > 5:
            print("  ⚠ WARNING: High saturation detected - possible overexposure!")
        if np.mean(dark_pcts) > 10:
            print("  ⚠ WARNING: Many dark pixels - possible underexposure!")
        
        # Create intensity analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Global histogram
        axes[0, 0].hist(all_intensities, bins=50, color='steelblue', edgecolor='black', alpha=0.7, density=True)
        axes[0, 0].axvline(np.mean(all_intensities), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(all_intensities):.3f}')
        axes[0, 0].set_xlabel('Pixel Intensity')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('Global Pixel Intensity Distribution', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Per-image mean distribution
        axes[0, 1].hist(image_means, bins=30, color='coral', edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(np.mean(image_means), color='darkred', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Image Mean Intensity')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Per-Image Mean Intensity Distribution', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Per-image std distribution
        axes[1, 0].hist(image_stds, bins=30, color='teal', edgecolor='black', alpha=0.7)
        axes[1, 0].set_xlabel('Image Std Dev')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Per-Image Contrast (Std Dev) Distribution', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Saturation analysis
        axes[1, 1].scatter(saturated_pcts, dark_pcts, alpha=0.5, c='purple', edgecolors='black')
        axes[1, 1].axhline(5, color='orange', linestyle='--', label='5% threshold')
        axes[1, 1].axvline(5, color='orange', linestyle='--')
        axes[1, 1].set_xlabel('% Saturated Pixels (>0.95)')
        axes[1, 1].set_ylabel('% Dark Pixels (<0.05)')
        axes[1, 1].set_title('Saturation vs Dark Pixel Analysis', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/05_intensity_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 05_intensity_analysis.png")

    # =========================================================================
    # SECTION 4: CONTRAST AND DYNAMIC RANGE
    # =========================================================================
    def _section_4_contrast_analysis(self):
        """Explore contrast and dynamic range with enhancement techniques."""
        self._print_header("SECTION 4: CONTRAST AND DYNAMIC RANGE EXPLORATION")
        
        if not SKIMAGE_AVAILABLE:
            print("  ⚠ scikit-image not available, skipping contrast analysis")
            return
        
        # Select a few representative images
        sample_files = np.random.choice(self.image_files, min(3, len(self.image_files)), replace=False)
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        
        for row, img_name in enumerate(sample_files):
            img_path = os.path.join(self.image_folder, img_name)
            img = self._load_image(img_path)
            
            if img is None:
                continue
            
            # Original
            axes[row, 0].imshow(img, cmap='gray')
            axes[row, 0].set_title(f'Original\n{img_name[:20]}...', fontsize=10)
            axes[row, 0].axis('off')
            
            # Histogram Equalization
            img_eq = exposure.equalize_hist(img)
            axes[row, 1].imshow(img_eq, cmap='gray')
            axes[row, 1].set_title('Histogram Equalization', fontsize=10)
            axes[row, 1].axis('off')
            
            # CLAHE
            img_clahe = exposure.equalize_adapthist(img, clip_limit=0.03)
            axes[row, 2].imshow(img_clahe, cmap='gray')
            axes[row, 2].set_title('CLAHE', fontsize=10)
            axes[row, 2].axis('off')
            
            # Intensity rescaling
            p2, p98 = np.percentile(img, (2, 98))
            img_rescale = exposure.rescale_intensity(img, in_range=(p2, p98))
            axes[row, 3].imshow(img_rescale, cmap='gray')
            axes[row, 3].set_title('Contrast Stretch (2-98%)', fontsize=10)
            axes[row, 3].axis('off')
        
        plt.suptitle('Contrast Enhancement Comparison\n(Understanding Sensitivity to Preprocessing)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/06_contrast_enhancement.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 06_contrast_enhancement.png")
        
        # Histogram comparison
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        
        img_path = os.path.join(self.image_folder, sample_files[0])
        img = self._load_image(img_path)
        
        if img is not None:
            axes[0].hist(img.flatten(), bins=50, color='steelblue', alpha=0.7)
            axes[0].set_title('Original Histogram')
            
            axes[1].hist(exposure.equalize_hist(img).flatten(), bins=50, color='coral', alpha=0.7)
            axes[1].set_title('After Hist. Equalization')
            
            axes[2].hist(exposure.equalize_adapthist(img).flatten(), bins=50, color='teal', alpha=0.7)
            axes[2].set_title('After CLAHE')
            
            p2, p98 = np.percentile(img, (2, 98))
            axes[3].hist(exposure.rescale_intensity(img, in_range=(p2, p98)).flatten(), bins=50, color='purple', alpha=0.7)
            axes[3].set_title('After Contrast Stretch')
        
        for ax in axes:
            ax.set_xlabel('Intensity')
            ax.set_ylabel('Count')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/07_histogram_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 07_histogram_comparison.png")

    # =========================================================================
    # SECTION 5: SPATIAL STATISTICS
    # =========================================================================
    def _section_5_spatial_statistics(self):
        """Compute mean and variance images to detect spatial biases."""
        self._print_header("SECTION 5: SPATIAL STATISTICS (Mean/Variance Images)")
        
        print("  Computing per-pixel statistics across dataset...")
        
        # Sample images and resize to common size for aggregation
        target_size = (256, 256)
        sample_files = np.random.choice(self.image_files, min(200, len(self.image_files)), replace=False)
        
        images_stack = []
        
        for img_name in sample_files:
            img_path = os.path.join(self.image_folder, img_name)
            img = self._load_image(img_path)
            if img is not None:
                # Resize to common size
                from PIL import Image
                img_pil = Image.fromarray((img * 255).astype(np.uint8))
                img_resized = np.array(img_pil.resize(target_size)) / 255.0
                images_stack.append(img_resized)
        
        if len(images_stack) < 10:
            print("  ⚠ Not enough images loaded for spatial statistics")
            return
        
        images_array = np.array(images_stack)
        
        # Compute statistics
        mean_image = np.mean(images_array, axis=0)
        var_image = np.var(images_array, axis=0)
        std_image = np.std(images_array, axis=0)
        
        self.stats['spatial'] = {
            'mean_image_mean': np.mean(mean_image),
            'variance_mean': np.mean(var_image),
            'high_variance_ratio': np.mean(var_image > np.percentile(var_image, 90))
        }
        
        print(f"  Computed from {len(images_stack)} images")
        print(f"  Mean image average intensity: {np.mean(mean_image):.4f}")
        print(f"  Average variance: {np.mean(var_image):.6f}")
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Mean image
        im1 = axes[0, 0].imshow(mean_image, cmap='gray')
        axes[0, 0].set_title('Per-Pixel Mean Image\n(Reveals structural patterns)', fontweight='bold')
        axes[0, 0].axis('off')
        plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)
        
        # Variance image
        im2 = axes[0, 1].imshow(var_image, cmap='hot')
        axes[0, 1].set_title('Per-Pixel Variance Map\n(High variance = diagnostic regions)', fontweight='bold')
        axes[0, 1].axis('off')
        plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)
        
        # Std image
        im3 = axes[0, 2].imshow(std_image, cmap='viridis')
        axes[0, 2].set_title('Per-Pixel Std Dev Map', fontweight='bold')
        axes[0, 2].axis('off')
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)
        
        # Histogram of variance
        axes[1, 0].hist(var_image.flatten(), bins=50, color='coral', edgecolor='black', alpha=0.7)
        axes[1, 0].set_xlabel('Variance')
        axes[1, 0].set_ylabel('Pixel Count')
        axes[1, 0].set_title('Variance Distribution Across Pixels', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Mean image histogram
        axes[1, 1].hist(mean_image.flatten(), bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        axes[1, 1].set_xlabel('Mean Intensity')
        axes[1, 1].set_ylabel('Pixel Count')
        axes[1, 1].set_title('Mean Image Intensity Distribution', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Edge detection on mean image to highlight structure
        if SCIPY_AVAILABLE:
            edges = sobel(mean_image)
            im4 = axes[1, 2].imshow(edges, cmap='gray')
            axes[1, 2].set_title('Edge Detection on Mean Image\n(Consistent structural elements)', fontweight='bold')
            axes[1, 2].axis('off')
            plt.colorbar(im4, ax=axes[1, 2], fraction=0.046)
        else:
            axes[1, 2].text(0.5, 0.5, 'Edge detection\nrequires scipy', ha='center', va='center')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/08_spatial_statistics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 08_spatial_statistics.png")
        
        # Save mean/var images as numpy arrays for future reference
        np.save(f'{self.output_folder}/mean_image.npy', mean_image)
        np.save(f'{self.output_folder}/variance_image.npy', var_image)
        print(f"  ✓ Saved: mean_image.npy, variance_image.npy")

    # =========================================================================
    # SECTION 5b: NORMAL VS ABNORMAL SPATIAL STATISTICS COMPARISON
    # =========================================================================
    def _section_5b_normal_vs_abnormal_spatial(self):
        """Compare spatial statistics between Normal and Abnormal cases."""
        self._print_header("SECTION 5b: NORMAL VS ABNORMAL SPATIAL COMPARISON")
        
        if self.label_col not in self.df.columns:
            print("  ⚠ Labels not available, skipping comparison")
            return
        
        # Split data by Normal vs Abnormal
        single_label_df = self.df[self.df[self.label_col].apply(lambda x: '|' not in str(x))]
        normal_df = single_label_df[single_label_df[self.label_col] == 'No Finding']
        abnormal_df = single_label_df[single_label_df[self.label_col] != 'No Finding']
        
        print(f"  Normal images available: {len(normal_df):,}")
        print(f"  Abnormal images available: {len(abnormal_df):,}")
        
        if len(normal_df) < 30 or len(abnormal_df) < 30:
            print("  ⚠ Not enough images for comparison")
            return
        
        target_size = (256, 256)
        from PIL import Image
        
        def compute_class_spatial_stats(df, n_samples=100):
            """Compute mean and variance images for a class."""
            sample = df.sample(min(n_samples, len(df)))
            images_stack = []
            
            for _, row in sample.iterrows():
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    img_pil = Image.fromarray((img * 255).astype(np.uint8))
                    img_resized = np.array(img_pil.resize(target_size)) / 255.0
                    images_stack.append(img_resized)
            
            if len(images_stack) < 10:
                return None, None, None
            
            images_array = np.array(images_stack)
            mean_img = np.mean(images_array, axis=0)
            var_img = np.var(images_array, axis=0)
            std_img = np.std(images_array, axis=0)
            return mean_img, var_img, std_img
        
        print("  Computing spatial statistics for Normal cases...")
        normal_mean, normal_var, normal_std = compute_class_spatial_stats(normal_df)
        
        print("  Computing spatial statistics for Abnormal cases...")
        abnormal_mean, abnormal_var, abnormal_std = compute_class_spatial_stats(abnormal_df)
        
        if normal_mean is None or abnormal_mean is None:
            print("  ⚠ Could not compute spatial statistics")
            return
        
        # Compute differences
        mean_diff = abnormal_mean - normal_mean
        var_diff = abnormal_var - normal_var
        std_diff = abnormal_std - normal_std
        abs_mean_diff = np.abs(mean_diff)
        
        # Statistics
        self.stats['normal_vs_abnormal'] = {
            'mean_diff_max': np.max(abs_mean_diff),
            'mean_diff_avg': np.mean(abs_mean_diff),
            'var_diff_avg': np.mean(np.abs(var_diff)),
            'high_diff_regions': np.mean(abs_mean_diff > np.percentile(abs_mean_diff, 90))
        }
        
        print(f"\n  Comparison Statistics:")
        print(f"    Max mean intensity difference: {np.max(abs_mean_diff):.4f}")
        print(f"    Avg mean intensity difference: {np.mean(abs_mean_diff):.4f}")
        print(f"    Pixels with significant difference (>90th pct): {np.mean(abs_mean_diff > np.percentile(abs_mean_diff, 90))*100:.1f}%")
        
        # Create comprehensive comparison visualization
        fig, axes = plt.subplots(3, 4, figsize=(24, 18))
        
        # Row 1: Mean images and difference
        im1 = axes[0, 0].imshow(normal_mean, cmap='gray', vmin=0, vmax=1)
        axes[0, 0].set_title('Normal - Mean Image', fontweight='bold', fontsize=11)
        axes[0, 0].axis('off')
        plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)
        
        im2 = axes[0, 1].imshow(abnormal_mean, cmap='gray', vmin=0, vmax=1)
        axes[0, 1].set_title('Abnormal - Mean Image', fontweight='bold', fontsize=11)
        axes[0, 1].axis('off')
        plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)
        
        im3 = axes[0, 2].imshow(mean_diff, cmap='RdBu_r', vmin=-0.2, vmax=0.2)
        axes[0, 2].set_title('DIFFERENCE (Abnormal - Normal)\nRed=Brighter in Abnormal, Blue=Darker', fontweight='bold', fontsize=10)
        axes[0, 2].axis('off')
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)
        
        im4 = axes[0, 3].imshow(abs_mean_diff, cmap='hot')
        axes[0, 3].set_title('ABSOLUTE DIFFERENCE\n(Regions of Maximum Change)', fontweight='bold', fontsize=10)
        axes[0, 3].axis('off')
        plt.colorbar(im4, ax=axes[0, 3], fraction=0.046)
        
        # Row 2: Variance images and difference
        im5 = axes[1, 0].imshow(normal_var, cmap='hot')
        axes[1, 0].set_title('Normal - Variance Map', fontweight='bold', fontsize=11)
        axes[1, 0].axis('off')
        plt.colorbar(im5, ax=axes[1, 0], fraction=0.046)
        
        im6 = axes[1, 1].imshow(abnormal_var, cmap='hot')
        axes[1, 1].set_title('Abnormal - Variance Map', fontweight='bold', fontsize=11)
        axes[1, 1].axis('off')
        plt.colorbar(im6, ax=axes[1, 1], fraction=0.046)
        
        im7 = axes[1, 2].imshow(var_diff, cmap='RdBu_r')
        axes[1, 2].set_title('VARIANCE DIFFERENCE\nRed=Higher Variance in Abnormal', fontweight='bold', fontsize=10)
        axes[1, 2].axis('off')
        plt.colorbar(im7, ax=axes[1, 2], fraction=0.046)
        
        # Histogram of differences
        axes[1, 3].hist(mean_diff.flatten(), bins=50, color='purple', alpha=0.7, edgecolor='black')
        axes[1, 3].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[1, 3].set_xlabel('Intensity Difference')
        axes[1, 3].set_ylabel('Pixel Count')
        axes[1, 3].set_title('Distribution of Mean Differences', fontweight='bold', fontsize=11)
        axes[1, 3].grid(True, alpha=0.3)
        
        # Row 3: Edge analysis comparison
        if SCIPY_AVAILABLE:
            normal_edges = sobel(normal_mean)
            abnormal_edges = sobel(abnormal_mean)
            edge_diff = abnormal_edges - normal_edges
            
            im8 = axes[2, 0].imshow(normal_edges, cmap='gray')
            axes[2, 0].set_title('Normal - Edge Map (Sobel)', fontweight='bold', fontsize=11)
            axes[2, 0].axis('off')
            plt.colorbar(im8, ax=axes[2, 0], fraction=0.046)
            
            im9 = axes[2, 1].imshow(abnormal_edges, cmap='gray')
            axes[2, 1].set_title('Abnormal - Edge Map (Sobel)', fontweight='bold', fontsize=11)
            axes[2, 1].axis('off')
            plt.colorbar(im9, ax=axes[2, 1], fraction=0.046)
            
            im10 = axes[2, 2].imshow(edge_diff, cmap='RdBu_r')
            axes[2, 2].set_title('EDGE DIFFERENCE\n(Structural Differences)', fontweight='bold', fontsize=10)
            axes[2, 2].axis('off')
            plt.colorbar(im10, ax=axes[2, 2], fraction=0.046)
            
            # Summary statistics bar chart
            techniques = ['Mean\nIntensity', 'Variance', 'Edge\nDensity']
            normal_vals = [np.mean(normal_mean), np.mean(normal_var)*10, np.mean(normal_edges)*10]
            abnormal_vals = [np.mean(abnormal_mean), np.mean(abnormal_var)*10, np.mean(abnormal_edges)*10]
            
            x = np.arange(len(techniques))
            width = 0.35
            
            axes[2, 3].bar(x - width/2, normal_vals, width, label='Normal', color='#2ecc71', alpha=0.8)
            axes[2, 3].bar(x + width/2, abnormal_vals, width, label='Abnormal', color='#e74c3c', alpha=0.8)
            axes[2, 3].set_xticks(x)
            axes[2, 3].set_xticklabels(techniques)
            axes[2, 3].set_ylabel('Value (normalized)')
            axes[2, 3].set_title('Summary: Normal vs Abnormal\n(Each Technique)', fontweight='bold', fontsize=11)
            axes[2, 3].legend()
            axes[2, 3].grid(True, alpha=0.3, axis='y')
        else:
            for i in range(4):
                axes[2, i].text(0.5, 0.5, 'Requires scipy', ha='center', va='center')
                axes[2, i].axis('off')
        
        plt.suptitle('SPATIAL STATISTICS: NORMAL vs ABNORMAL COMPARISON\n(Detecting Where Disease Manifests in Image Space)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/08b_normal_vs_abnormal_spatial.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 08b_normal_vs_abnormal_spatial.png")
        
        # Save numpy arrays
        np.save(f'{self.output_folder}/normal_mean_image.npy', normal_mean)
        np.save(f'{self.output_folder}/abnormal_mean_image.npy', abnormal_mean)
        np.save(f'{self.output_folder}/mean_diff_image.npy', mean_diff)
        print(f"  ✓ Saved: normal_mean_image.npy, abnormal_mean_image.npy, mean_diff_image.npy")
        
        # Interpretation
        print("\n  Interpretation Guide:")
        print("    - Red regions in difference maps = Abnormal cases brighter/more variable")
        print("    - Blue regions = Normal cases brighter/more variable")
        print("    - Hot spots in absolute difference = Key diagnostic regions")
        print("    - If differences are concentrated in lung fields = expected")
        print("    - If differences are at borders/corners = potential dataset bias")

    # =========================================================================
    # SECTION 6: EDGE AND TEXTURE ANALYSIS
    # =========================================================================
    def _section_6_edge_texture_analysis(self):
        """Analyze edge and texture features."""
        self._print_header("SECTION 6: EDGE AND TEXTURE ANALYSIS")
        
        if not SCIPY_AVAILABLE:
            print("  ⚠ scipy not available, skipping edge analysis")
            return
        
        # Select sample images
        sample_files = np.random.choice(self.image_files, min(3, len(self.image_files)), replace=False)
        
        fig, axes = plt.subplots(3, 5, figsize=(25, 15))
        
        edge_densities = []
        
        for row, img_name in enumerate(sample_files):
            img_path = os.path.join(self.image_folder, img_name)
            img = self._load_image(img_path)
            
            if img is None:
                continue
            
            # Original
            axes[row, 0].imshow(img, cmap='gray')
            axes[row, 0].set_title(f'Original\n{img_name[:15]}...', fontsize=9)
            axes[row, 0].axis('off')
            
            # Sobel edges
            sobel_h = sobel(img, axis=0)
            sobel_v = sobel(img, axis=1)
            sobel_mag = np.sqrt(sobel_h**2 + sobel_v**2)
            axes[row, 1].imshow(sobel_mag, cmap='gray')
            axes[row, 1].set_title('Sobel Edge Detection', fontsize=9)
            axes[row, 1].axis('off')
            
            # Laplacian
            lap = laplace(img)
            axes[row, 2].imshow(np.abs(lap), cmap='gray')
            axes[row, 2].set_title('Laplacian', fontsize=9)
            axes[row, 2].axis('off')
            
            # High-pass filter (edges)
            if SKIMAGE_AVAILABLE:
                edges_canny = filters.sobel(img)
                axes[row, 3].imshow(edges_canny, cmap='gray')
                axes[row, 3].set_title('Sobel (skimage)', fontsize=9)
                
                # LBP texture
                try:
                    lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
                    axes[row, 4].imshow(lbp, cmap='gray')
                    axes[row, 4].set_title('Local Binary Pattern', fontsize=9)
                except:
                    axes[row, 4].text(0.5, 0.5, 'LBP failed', ha='center', va='center')
            else:
                axes[row, 3].text(0.5, 0.5, 'Requires skimage', ha='center', va='center')
                axes[row, 4].text(0.5, 0.5, 'Requires skimage', ha='center', va='center')
            
            axes[row, 3].axis('off')
            axes[row, 4].axis('off')
            
            # Track edge density
            edge_densities.append(np.mean(sobel_mag > np.percentile(sobel_mag, 90)))
        
        plt.suptitle('Edge and Texture Analysis\n(High edge density in non-anatomical areas = artifacts)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/09_edge_texture.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 09_edge_texture.png")
        
        print(f"  Average edge density (>90th percentile): {np.mean(edge_densities):.4f}")

    # =========================================================================
    # SECTION 7: PER-CLASS COMPARISON
    # =========================================================================
    def _section_7_class_comparison(self):
        """Compare intensity statistics across disease classes."""
        self._print_header("SECTION 7: PER-CLASS INTENSITY COMPARISON")
        
        if self.label_col not in self.df.columns:
            print("  ⚠ Labels not available, skipping class comparison")
            return
        
        # Get single-label data for clean comparison
        single_label_df = self.df[self.df[self.label_col].apply(lambda x: '|' not in str(x))]
        top_classes = single_label_df[self.label_col].value_counts().head(8).index.tolist()
        
        class_stats = {}
        
        for label in top_classes:
            class_df = single_label_df[single_label_df[self.label_col] == label]
            sample = class_df.sample(min(30, len(class_df)))
            
            means = []
            stds = []
            
            for _, row in sample.iterrows():
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    means.append(np.mean(img))
                    stds.append(np.std(img))
            
            if means:
                class_stats[label] = {
                    'mean': np.mean(means),
                    'std': np.std(means),
                    'contrast_mean': np.mean(stds),
                    'n': len(means)
                }
        
        if not class_stats:
            print("  ⚠ Could not compute class statistics")
            return
        
        # Print statistics
        print("  Per-Class Intensity Statistics:")
        for label, stats_dict in sorted(class_stats.items(), key=lambda x: x[1]['mean'], reverse=True):
            print(f"    {label[:25]:25s}: mean={stats_dict['mean']:.4f} ± {stats_dict['std']:.4f} (n={stats_dict['n']})")
        
        # Check for scanner bias (one class systematically brighter/darker)
        means = [s['mean'] for s in class_stats.values()]
        if max(means) - min(means) > 0.1:
            print(f"\n  ⚠ WARNING: Significant intensity difference ({max(means) - min(means):.3f}) between classes!")
            print("     This may indicate scanner bias - models might learn exposure, not pathology!")
        
        # Create comparison plots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        labels = list(class_stats.keys())
        means = [class_stats[l]['mean'] for l in labels]
        stds = [class_stats[l]['std'] for l in labels]
        contrasts = [class_stats[l]['contrast_mean'] for l in labels]
        
        # Truncate labels for display
        labels_short = [l[:15] + '...' if len(l) > 15 else l for l in labels]
        
        # Mean intensity by class
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(labels)))
        axes[0].barh(range(len(labels)), means, xerr=stds, color=colors, alpha=0.8, capsize=3, edgecolor='black')
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_yticklabels(labels_short)
        axes[0].set_xlabel('Mean Intensity')
        axes[0].set_title('Mean Intensity by Class\n(Large differences = potential scanner bias)', fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='x')
        axes[0].axvline(np.mean(means), color='red', linestyle='--', label='Overall Mean')
        axes[0].legend()
        
        # Contrast by class
        axes[1].barh(range(len(labels)), contrasts, color=colors, alpha=0.8, edgecolor='black')
        axes[1].set_yticks(range(len(labels)))
        axes[1].set_yticklabels(labels_short)
        axes[1].set_xlabel('Mean Contrast (Std Dev)')
        axes[1].set_title('Contrast by Class\n(Within-image variability)', fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/10_class_intensity_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 10_class_intensity_comparison.png")
        
        self.stats['class_comparison'] = class_stats

    # =========================================================================
    # SECTION 8: DIMENSIONALITY REDUCTION
    # =========================================================================
    def _section_8_dimensionality_reduction(self):
        """Apply PCA and t-SNE to visualize image clustering."""
        self._print_header("SECTION 8: DIMENSIONALITY REDUCTION (PCA & t-SNE)")
        
        if not SKLEARN_AVAILABLE:
            print("  ⚠ scikit-learn not available, skipping dimensionality reduction")
            return
        
        if self.label_col not in self.df.columns:
            print("  ⚠ Labels not available, skipping dimensionality reduction")
            return
        
        print("  Extracting image features for dimensionality reduction...")
        
        # Get labeled images
        single_label_df = self.df[self.df[self.label_col].apply(lambda x: '|' not in str(x))]
        top_classes = single_label_df[self.label_col].value_counts().head(5).index.tolist()
        
        # Sample images per class
        features = []
        labels = []
        target_size = (64, 64)  # Small size for speed
        
        for label in top_classes:
            class_df = single_label_df[single_label_df[self.label_col] == label]
            sample = class_df.sample(min(50, len(class_df)))
            
            for _, row in sample.iterrows():
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    from PIL import Image
                    img_pil = Image.fromarray((img * 255).astype(np.uint8))
                    img_resized = np.array(img_pil.resize(target_size)).flatten() / 255.0
                    features.append(img_resized)
                    labels.append(label[:12] if len(label) > 12 else label)
        
        if len(features) < 20:
            print("  ⚠ Not enough images for dimensionality reduction")
            return
        
        X = np.array(features)
        y = np.array(labels)
        
        print(f"  Extracted features from {len(X)} images")
        
        # PCA
        print("  Computing PCA...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        pca = PCA(n_components=50)
        X_pca = pca.fit_transform(X_scaled)
        
        explained_var = np.cumsum(pca.explained_variance_ratio_)
        n_components_90 = np.argmax(explained_var >= 0.9) + 1
        print(f"  PCA: {n_components_90} components explain 90% variance")
        
        # t-SNE on PCA features
        print("  Computing t-SNE (this may take a moment)...")
        tsne = TSNE(n_components=2, random_state=self.random_state, perplexity=min(30, len(X)//4))
        X_tsne = tsne.fit_transform(X_pca[:, :20])  # Use top 20 PCA components
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # PCA variance explained
        axes[0].plot(range(1, len(explained_var)+1), explained_var, 'b-o', markersize=4)
        axes[0].axhline(0.9, color='red', linestyle='--', label='90% threshold')
        axes[0].axvline(n_components_90, color='green', linestyle='--', label=f'{n_components_90} components')
        axes[0].set_xlabel('Number of Components')
        axes[0].set_ylabel('Cumulative Explained Variance')
        axes[0].set_title('PCA Explained Variance', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # PCA 2D projection
        unique_labels = list(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        for i, label in enumerate(unique_labels):
            mask = y == label
            axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], label=label, alpha=0.6, s=50)
        axes[1].set_xlabel('PC1')
        axes[1].set_ylabel('PC2')
        axes[1].set_title('PCA 2D Projection by Class', fontweight='bold')
        axes[1].legend(loc='upper right', fontsize=8)
        axes[1].grid(True, alpha=0.3)
        
        # t-SNE 2D projection
        for i, label in enumerate(unique_labels):
            mask = y == label
            axes[2].scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[colors[i]], label=label, alpha=0.6, s=50)
        axes[2].set_xlabel('t-SNE 1')
        axes[2].set_ylabel('t-SNE 2')
        axes[2].set_title('t-SNE 2D Projection by Class\n(Clear separation = potential bias)', fontweight='bold')
        axes[2].legend(loc='upper right', fontsize=8)
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/11_dimensionality_reduction.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 11_dimensionality_reduction.png")
        
        # Create 3D visualizations
        print("  Creating 3D visualizations...")
        from mpl_toolkits.mplot3d import Axes3D
        
        # 3D t-SNE
        print("  Computing 3D t-SNE...")
        tsne_3d = TSNE(n_components=3, random_state=self.random_state, perplexity=min(30, len(X)//4))
        X_tsne_3d = tsne_3d.fit_transform(X_pca[:, :20])
        
        fig = plt.figure(figsize=(20, 8))
        
        # 3D PCA plot
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        for i, label in enumerate(unique_labels):
            mask = y == label
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], 
                       c=[colors[i]], label=label, alpha=0.6, s=50)
        ax1.set_xlabel('PC1', fontsize=10)
        ax1.set_ylabel('PC2', fontsize=10)
        ax1.set_zlabel('PC3', fontsize=10)
        ax1.set_title('3D PCA Projection\n(First 3 Principal Components)', fontweight='bold', fontsize=12)
        ax1.legend(loc='upper right', fontsize=8)
        ax1.view_init(elev=20, azim=45)
        
        # 3D t-SNE plot
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        for i, label in enumerate(unique_labels):
            mask = y == label
            ax2.scatter(X_tsne_3d[mask, 0], X_tsne_3d[mask, 1], X_tsne_3d[mask, 2],
                       c=[colors[i]], label=label, alpha=0.6, s=50)
        ax2.set_xlabel('t-SNE 1', fontsize=10)
        ax2.set_ylabel('t-SNE 2', fontsize=10)
        ax2.set_zlabel('t-SNE 3', fontsize=10)
        ax2.set_title('3D t-SNE Projection\n(Non-linear Dimensionality Reduction)', fontweight='bold', fontsize=12)
        ax2.legend(loc='upper right', fontsize=8)
        ax2.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/11b_3d_projections.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 11b_3d_projections.png")
        
        # Create dimension reduction explanation visualization
        fig, axes = plt.subplots(2, 3, figsize=(20, 14))
        
        # Row 1: Conceptual dimension reduction flow
        # Original high-dimensional space (represented as heatmap)
        axes[0, 0].imshow(X[:min(50, len(X)), :100].T, aspect='auto', cmap='viridis')
        axes[0, 0].set_xlabel('Samples')
        axes[0, 0].set_ylabel('Original Features (first 100 of 4096)')
        axes[0, 0].set_title(f'Original: {X.shape[1]} Dimensions\n(Each row = one pixel feature)', fontweight='bold')
        
        # PCA components importance
        pc_importance = pca.explained_variance_ratio_[:20]
        axes[0, 1].bar(range(1, 21), pc_importance, color='steelblue', alpha=0.8, edgecolor='black')
        axes[0, 1].set_xlabel('Principal Component')
        axes[0, 1].set_ylabel('Variance Explained')
        axes[0, 1].set_title('PCA: How Each Component\nContributes to Total Variance', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # After PCA reduction (heatmap of top 20 components)
        axes[0, 2].imshow(X_pca[:min(50, len(X)), :20].T, aspect='auto', cmap='coolwarm')
        axes[0, 2].set_xlabel('Samples')
        axes[0, 2].set_ylabel('PCA Components (top 20)')
        axes[0, 2].set_title('After PCA: 20 Dimensions\n(Ordered by importance)', fontweight='bold')
        
        # Row 2: Multiple angle views of 3D t-SNE
        angles = [(20, 0), (20, 90), (20, 180)]
        titles = ['View 1 (Front)', 'View 2 (Side)', 'View 3 (Back)']
        
        for col, (elev, azim) in enumerate(angles):
            ax = fig.add_subplot(2, 3, 4 + col, projection='3d')
            for i, label in enumerate(unique_labels):
                mask = y == label
                ax.scatter(X_tsne_3d[mask, 0], X_tsne_3d[mask, 1], X_tsne_3d[mask, 2],
                          c=[colors[i]], label=label if col == 0 else None, alpha=0.6, s=40)
            ax.set_xlabel('t-SNE 1', fontsize=9)
            ax.set_ylabel('t-SNE 2', fontsize=9)
            ax.set_zlabel('t-SNE 3', fontsize=9)
            ax.set_title(f'{titles[col]} (azim={azim}°)', fontweight='bold', fontsize=11)
            ax.view_init(elev=elev, azim=azim)
            if col == 0:
                ax.legend(loc='upper left', fontsize=7)
        
        # Clear the original 2D subplots at bottom row (we replaced them with 3D)
        for idx in range(3, 6):
            if idx < len(axes.flatten()):
                axes.flatten()[idx].remove()
        
        plt.suptitle('DIMENSIONALITY REDUCTION: From 4096 → 3 Dimensions\n'
                    'Left: Original data | Center: PCA importance | Right: Reduced representation',
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/11c_dimension_reduction_explained.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 11c_dimension_reduction_explained.png")
        
        # Check for suspicious separation
        print("\n  Interpretation Guide:")
        print("    - Well-separated clusters may indicate real class differences OR dataset bias")
        print("    - Perfect separation before training is suspicious - biology is messy!")
        print("    - Overlapping clusters suggest model will need to learn subtle features")
        print("    - 3D views reveal structure hidden in 2D projections")

    # =========================================================================
    # SECTION 8b: COMPREHENSIVE NORMAL VS ABNORMAL COMPARISON
    # =========================================================================
    def _section_8b_comprehensive_normal_abnormal(self):
        """Comprehensive comparison of Normal vs Abnormal across all techniques."""
        self._print_header("SECTION 8b: COMPREHENSIVE NORMAL VS ABNORMAL COMPARISON")
        
        if self.label_col not in self.df.columns:
            print("  ⚠ Labels not available, skipping comparison")
            return
        
        # Separate Normal vs Abnormal
        single_label_df = self.df[self.df[self.label_col].apply(lambda x: '|' not in str(x))]
        normal_df = single_label_df[single_label_df[self.label_col] == 'No Finding']
        abnormal_df = single_label_df[single_label_df[self.label_col] != 'No Finding']
        
        if len(normal_df) < 30 or len(abnormal_df) < 30:
            print("  ⚠ Not enough data for comparison")
            return
        
        print(f"  Comparing {len(normal_df):,} Normal vs {len(abnormal_df):,} Abnormal images")
        
        # Sample images for analysis
        n_samples = min(100, len(normal_df), len(abnormal_df))
        normal_sample = normal_df.sample(n_samples)
        abnormal_sample = abnormal_df.sample(n_samples)
        
        # Collect statistics for both groups
        def collect_image_stats(df_sample):
            stats = {'mean': [], 'std': [], 'max': [], 'min': [], 
                    'saturated': [], 'dark': [], 'edge_density': []}
            
            for _, row in df_sample.iterrows():
                img_path = os.path.join(self.image_folder, row[self.image_col])
                img = self._load_image(img_path)
                if img is not None:
                    stats['mean'].append(np.mean(img))
                    stats['std'].append(np.std(img))
                    stats['max'].append(np.max(img))
                    stats['min'].append(np.min(img))
                    stats['saturated'].append(np.mean(img > 0.95) * 100)
                    stats['dark'].append(np.mean(img < 0.05) * 100)
                    
                    # Edge density
                    if SCIPY_AVAILABLE:
                        edges = sobel(img)
                        stats['edge_density'].append(np.mean(edges))
            return stats
        
        print("  Computing statistics for Normal images...")
        normal_stats = collect_image_stats(normal_sample)
        
        print("  Computing statistics for Abnormal images...")
        abnormal_stats = collect_image_stats(abnormal_sample)
        
        # Create comprehensive comparison figure
        fig, axes = plt.subplots(3, 3, figsize=(20, 18))
        
        # ===== ROW 1: Intensity Distribution Comparison =====
        # 1.1: Histogram overlay
        axes[0, 0].hist(normal_stats['mean'], bins=30, alpha=0.6, color='#2ecc71', 
                       label='Normal', density=True, edgecolor='black')
        axes[0, 0].hist(abnormal_stats['mean'], bins=30, alpha=0.6, color='#e74c3c', 
                       label='Abnormal', density=True, edgecolor='black')
        axes[0, 0].axvline(np.mean(normal_stats['mean']), color='green', linestyle='--', linewidth=2)
        axes[0, 0].axvline(np.mean(abnormal_stats['mean']), color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Mean Intensity')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('INTENSITY: Mean Distribution\n(Overlapping = similar exposure)', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 1.2: Contrast (std) comparison
        axes[0, 1].hist(normal_stats['std'], bins=30, alpha=0.6, color='#2ecc71', 
                       label='Normal', density=True, edgecolor='black')
        axes[0, 1].hist(abnormal_stats['std'], bins=30, alpha=0.6, color='#e74c3c', 
                       label='Abnormal', density=True, edgecolor='black')
        axes[0, 1].set_xlabel('Standard Deviation (Contrast)')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].set_title('CONTRAST: Std Dev Distribution\n(Higher = more variation)', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 1.3: Box plot comparison of key metrics
        metrics_normal = [np.mean(normal_stats['mean']), np.mean(normal_stats['std']), 
                         np.mean(normal_stats['edge_density'])*10]
        metrics_abnormal = [np.mean(abnormal_stats['mean']), np.mean(abnormal_stats['std']),
                           np.mean(abnormal_stats['edge_density'])*10]
        
        x = np.arange(3)
        width = 0.35
        axes[0, 2].bar(x - width/2, metrics_normal, width, label='Normal', color='#2ecc71', alpha=0.8)
        axes[0, 2].bar(x + width/2, metrics_abnormal, width, label='Abnormal', color='#e74c3c', alpha=0.8)
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(['Mean\nIntensity', 'Contrast\n(Std)', 'Edge\nDensity×10'])
        axes[0, 2].set_ylabel('Value')
        axes[0, 2].set_title('KEY METRICS COMPARISON\n(All Techniques Summary)', fontweight='bold')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3, axis='y')
        
        # ===== ROW 2: Edge and Texture Comparison =====
        # 2.1: Edge density distribution
        if normal_stats['edge_density']:
            axes[1, 0].hist(normal_stats['edge_density'], bins=30, alpha=0.6, color='#2ecc71',
                           label='Normal', density=True, edgecolor='black')
            axes[1, 0].hist(abnormal_stats['edge_density'], bins=30, alpha=0.6, color='#e74c3c',
                           label='Abnormal', density=True, edgecolor='black')
            axes[1, 0].set_xlabel('Edge Density (Sobel)')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_title('EDGE: Edge Density Distribution\n(Higher = more structural detail)', fontweight='bold')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 2.2: Scatter plot - Mean vs Std
        axes[1, 1].scatter(normal_stats['mean'], normal_stats['std'], alpha=0.5, 
                          c='#2ecc71', label='Normal', s=50, edgecolors='black')
        axes[1, 1].scatter(abnormal_stats['mean'], abnormal_stats['std'], alpha=0.5,
                          c='#e74c3c', label='Abnormal', s=50, edgecolors='black')
        axes[1, 1].set_xlabel('Mean Intensity')
        axes[1, 1].set_ylabel('Contrast (Std Dev)')
        axes[1, 1].set_title('MEAN vs CONTRAST\n(Cluster separation = distinguishable)', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 2.3: Dynamic range comparison
        normal_range = np.array(normal_stats['max']) - np.array(normal_stats['min'])
        abnormal_range = np.array(abnormal_stats['max']) - np.array(abnormal_stats['min'])
        
        axes[1, 2].hist(normal_range, bins=30, alpha=0.6, color='#2ecc71',
                       label='Normal', density=True, edgecolor='black')
        axes[1, 2].hist(abnormal_range, bins=30, alpha=0.6, color='#e74c3c',
                       label='Abnormal', density=True, edgecolor='black')
        axes[1, 2].set_xlabel('Dynamic Range (Max - Min)')
        axes[1, 2].set_ylabel('Density')
        axes[1, 2].set_title('DYNAMIC RANGE\n(Use of intensity spectrum)', fontweight='bold')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        # ===== ROW 3: Statistical Tests and Summary =====
        # 3.1: Violin plots
        data = [normal_stats['mean'], abnormal_stats['mean']]
        parts = axes[2, 0].violinplot(data, positions=[0, 1], showmeans=True, showmedians=True)
        parts['bodies'][0].set_facecolor('#2ecc71')
        parts['bodies'][1].set_facecolor('#e74c3c')
        for pc in parts['bodies']:
            pc.set_alpha(0.6)
        axes[2, 0].set_xticks([0, 1])
        axes[2, 0].set_xticklabels(['Normal', 'Abnormal'])
        axes[2, 0].set_ylabel('Mean Intensity')
        axes[2, 0].set_title('INTENSITY DISTRIBUTION (Violin)\n(Shape shows data spread)', fontweight='bold')
        axes[2, 0].grid(True, alpha=0.3, axis='y')
        
        # 3.2: Statistical difference summary
        t_stat_mean, p_value_mean = stats.ttest_ind(normal_stats['mean'], abnormal_stats['mean']) if SCIPY_AVAILABLE else (0, 1)
        t_stat_std, p_value_std = stats.ttest_ind(normal_stats['std'], abnormal_stats['std']) if SCIPY_AVAILABLE else (0, 1)
        
        # Calculate effect sizes (Cohen's d)
        def cohens_d(group1, group2):
            n1, n2 = len(group1), len(group2)
            var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
            pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
            return (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0
        
        effect_mean = cohens_d(normal_stats['mean'], abnormal_stats['mean'])
        effect_std = cohens_d(normal_stats['std'], abnormal_stats['std'])
        effect_edge = cohens_d(normal_stats['edge_density'], abnormal_stats['edge_density']) if normal_stats['edge_density'] else 0
        
        summary_text = f"""STATISTICAL SIGNIFICANCE SUMMARY

Mean Intensity:
  Normal: {np.mean(normal_stats['mean']):.4f} ± {np.std(normal_stats['mean']):.4f}
  Abnormal: {np.mean(abnormal_stats['mean']):.4f} ± {np.std(abnormal_stats['mean']):.4f}
  p-value: {p_value_mean:.4f} {'(Significant)' if p_value_mean < 0.05 else '(Not Significant)'}
  Effect Size (Cohen's d): {effect_mean:.3f}

Contrast (Std Dev):
  Normal: {np.mean(normal_stats['std']):.4f} ± {np.std(normal_stats['std']):.4f}
  Abnormal: {np.mean(abnormal_stats['std']):.4f} ± {np.std(abnormal_stats['std']):.4f}
  p-value: {p_value_std:.4f} {'(Significant)' if p_value_std < 0.05 else '(Not Significant)'}
  Effect Size (Cohen's d): {effect_std:.3f}

Edge Density:
  Normal: {np.mean(normal_stats['edge_density']):.6f}
  Abnormal: {np.mean(abnormal_stats['edge_density']):.6f}
  Effect Size (Cohen's d): {effect_edge:.3f}

Effect Size Interpretation:
  |d| < 0.2: Negligible | 0.2-0.5: Small
  0.5-0.8: Medium | > 0.8: Large"""
        
        axes[2, 1].text(0.05, 0.95, summary_text, transform=axes[2, 1].transAxes,
                       fontsize=9, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        axes[2, 1].axis('off')
        axes[2, 1].set_title('STATISTICAL TEST RESULTS', fontweight='bold')
        
        # 3.3: Key differences summary
        differences = []
        if effect_mean > 0.2:
            differences.append(f"✓ Intensity differs (d={effect_mean:.2f})")
        else:
            differences.append(f"✗ Intensity similar (d={effect_mean:.2f})")
        if effect_std > 0.2:
            differences.append(f"✓ Contrast differs (d={effect_std:.2f})")
        else:
            differences.append(f"✗ Contrast similar (d={effect_std:.2f})")
        if effect_edge > 0.2:
            differences.append(f"✓ Edge density differs (d={effect_edge:.2f})")
        else:
            differences.append(f"✗ Edge density similar (d={effect_edge:.2f})")
        
        # Risk assessment
        if abs(effect_mean) < 0.2 and abs(effect_std) < 0.2:
            risk = "⚠ LOW RISK: Similar distributions"
        elif abs(effect_mean) > 0.8 or abs(effect_std) > 0.8:
            risk = "🚨 HIGH RISK: Large differences may indicate bias!"
        else:
            risk = "⚡ MODERATE: Some differences detected"
        
        conclusion = f"""MAIN DIFFERENCES SUMMARY

{chr(10).join(differences)}

{risk}

INTERPRETATION:
• Large effect sizes without pathological basis
  may indicate dataset bias
• Similar distributions suggest model must
  learn subtle features
• Differences in lung regions = expected
• Differences at borders = potential leak"""
        
        axes[2, 2].text(0.05, 0.95, conclusion, transform=axes[2, 2].transAxes,
                       fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[2, 2].axis('off')
        axes[2, 2].set_title('CONCLUSIONS', fontweight='bold')
        
        plt.suptitle('COMPREHENSIVE NORMAL vs ABNORMAL COMPARISON\n'
                    'Analyzing Differences Across All Techniques',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/12_comprehensive_normal_abnormal.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: 12_comprehensive_normal_abnormal.png")
        
        # Print summary
        print(f"\n  Key Findings:")
        print(f"    Mean Intensity - Normal: {np.mean(normal_stats['mean']):.4f}, Abnormal: {np.mean(abnormal_stats['mean']):.4f}")
        print(f"    Contrast - Normal: {np.mean(normal_stats['std']):.4f}, Abnormal: {np.mean(abnormal_stats['std']):.4f}")
        print(f"    Effect Size (Mean): {effect_mean:.3f}")
        print(f"    Effect Size (Contrast): {effect_std:.3f}")
        print(f"\n    {risk}")

    # =========================================================================
    # SECTION 9: GENERATE REPORT
    # =========================================================================
    def _section_9_generate_report(self):
        """Generate comprehensive EDA report."""
        self._print_header("SECTION 9: GENERATING REPORT")
        
        # Text report
        report_path = f'{self.output_folder}/image_eda_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("               X-RAY IMAGE EXPLORATORY DATA ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("1. DATASET OVERVIEW\n")
            f.write("-"*40 + "\n")
            f.write(f"Total Images: {len(self.image_files):,}\n")
            f.write(f"Total Records in CSV: {len(self.df):,}\n\n")
            
            if 'class_counts' in self.stats:
                f.write("2. CLASS DISTRIBUTION\n")
                f.write("-"*40 + "\n")
                for label, count in sorted(self.stats['class_counts'].items(), key=lambda x: -x[1])[:10]:
                    f.write(f"  {label}: {count:,}\n")
                f.write(f"\nImbalance Ratio: {self.stats.get('imbalance_ratio', 'N/A')}\n\n")
            
            if 'intensity' in self.stats:
                f.write("3. INTENSITY STATISTICS\n")
                f.write("-"*40 + "\n")
                for key, value in self.stats['intensity'].items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write("\n")
            
            if 'dimensions' in self.stats:
                f.write("4. IMAGE DIMENSIONS\n")
                f.write("-"*40 + "\n")
                for key, value in self.stats['dimensions'].items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"  ✓ Saved: image_eda_report.txt")
        
        # Markdown report
        md_path = f'{self.output_folder}/image_eda_report.md'
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write("# X-Ray Image EDA Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            f.write("## Dataset Overview\n\n")
            f.write(f"- **Total Images:** {len(self.image_files):,}\n")
            f.write(f"- **Total Records:** {len(self.df):,}\n\n")
            
            f.write("## Generated Visualizations\n\n")
            f.write("1. `01_class_distribution.png` - Class balance analysis\n")
            f.write("2. `02_dimensions_analysis.png` - Image dimensions and aspect ratios\n")
            f.write("3. `03_visual_samples.png` - Sample images per class\n")
            f.write("4. `04_normal_vs_abnormal_samples.png` - Normal vs Abnormal comparison\n")
            f.write("5. `05_intensity_analysis.png` - Pixel intensity distributions\n")
            f.write("6. `06_contrast_enhancement.png` - Contrast enhancement comparison\n")
            f.write("7. `07_histogram_comparison.png` - Before/after enhancement histograms\n")
            f.write("8. `08_spatial_statistics.png` - Mean/variance images\n")
            f.write("9. `09_edge_texture.png` - Edge and texture analysis\n")
            f.write("10. `10_class_intensity_comparison.png` - Per-class intensity\n")
            f.write("11. `11_dimensionality_reduction.png` - PCA and t-SNE projections\n\n")
            
            f.write("## Risk Statements\n\n")
            f.write("> Based on this analysis, the following potential dataset risks should be considered:\n\n")
            
            if self.stats.get('imbalance_ratio', 1) > 5:
                f.write("- ⚠ **Class Imbalance**: Severe imbalance detected. Model may learn epidemiology, not pathology.\n")
            
            if self.stats.get('dimensions', {}).get('unique_dimensions', 1) > 1:
                f.write("- ⚠ **Mixed Resolutions**: Different image sizes may require careful preprocessing.\n")
            
            if 'intensity' in self.stats and self.stats['intensity'].get('saturated_pct', 0) > 5:
                f.write("- ⚠ **Saturation Issues**: High saturation may indicate lost diagnostic detail.\n")
            
            f.write("\n---\n\n")
            f.write(f"*Report generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')}*\n")
        
        print(f"  ✓ Saved: image_eda_report.md")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Configuration
    IMAGE_FOLDER = r'd:\Medicostream\Image_data'
    CSV_PATH = r'd:\Medicostream\Image_csv_sync_Output\final_synced_data.csv'
    OUTPUT_FOLDER = r'd:\Medicostream\Image_EDA_Output'
    
    print("\n" + "="*80)
    print("STARTING COMPREHENSIVE X-RAY IMAGE EDA")
    print("="*80)
    
    # Initialize and run
    eda = XRayImageEDA(
        image_folder=IMAGE_FOLDER,
        csv_path=CSV_PATH,
        output_folder=OUTPUT_FOLDER,
        image_col='image_index',
        label_col='finding_labels',
        sample_size=500
    )
    
    try:
        stats = eda.run_full_eda()
        
        print("\n" + "📊 Generated Analyses:")
        print("  1. Class distribution and imbalance analysis")
        print("  2. Image dimension and aspect ratio analysis")
        print("  3. Visual sample grids per diagnostic class")
        print("  4. Normal vs Abnormal comparison grid")
        print("  5. Pixel intensity distribution analysis")
        print("  6. Contrast enhancement comparison (Original/HistEq/CLAHE)")
        print("  7. Histogram before/after enhancement")
        print("  8. Spatial statistics (mean/variance images)")
        print("  9. Edge and texture analysis (Sobel/Laplacian/LBP)")
        print("  10. Per-class intensity comparison")
        print("  11. Dimensionality reduction (PCA/t-SNE)")
        
        print("\n📄 Generated Reports:")
        print("  • image_eda_report.txt")
        print("  • image_eda_report.md")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
