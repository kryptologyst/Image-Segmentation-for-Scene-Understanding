"""
Visualization utilities for image segmentation results.

This module provides functions for creating visualizations of segmentation results,
including side-by-side comparisons, class statistics, and interactive plots.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class SegmentationVisualizer:
    """Visualization utilities for segmentation results."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size for plots
        """
        self.figsize = figsize
        self._setup_matplotlib()
    
    def _setup_matplotlib(self) -> None:
        """Setup matplotlib with better defaults."""
        plt.style.use('default')
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.size'] = 10
    
    def plot_segmentation_comparison(
        self,
        original_image: Union[str, Path, Image.Image, np.ndarray],
        segmentation_mask: np.ndarray,
        colored_mask: np.ndarray,
        title: str = "Segmentation Results",
        save_path: Optional[Union[str, Path]] = None
    ) -> plt.Figure:
        """
        Create a side-by-side comparison of original image and segmentation.
        
        Args:
            original_image: Original input image
            segmentation_mask: Raw segmentation mask
            colored_mask: Colored segmentation visualization
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Load original image if it's a path
        if isinstance(original_image, (str, Path)):
            original_image = Image.open(original_image)
        elif isinstance(original_image, Image.Image):
            original_image = np.array(original_image)
        
        # Plot original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Plot raw segmentation mask
        im1 = axes[1].imshow(segmentation_mask, cmap='tab20')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Plot colored segmentation
        axes[2].imshow(colored_mask)
        axes[2].set_title('Colored Segmentation')
        axes[2].axis('off')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Plot saved to {save_path}")
        
        return fig
    
    def plot_class_statistics(
        self,
        statistics: Dict[str, int],
        title: str = "Class Distribution",
        save_path: Optional[Union[str, Path]] = None
    ) -> plt.Figure:
        """
        Create a bar plot of class statistics.
        
        Args:
            statistics: Dictionary mapping class names to pixel counts
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        if not statistics:
            logger.warning("No statistics provided for plotting")
            return plt.figure()
        
        # Sort by pixel count (descending)
        sorted_stats = sorted(statistics.items(), key=lambda x: x[1], reverse=True)
        classes, counts = zip(*sorted_stats)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(range(len(classes)), counts, color='skyblue', edgecolor='navy', alpha=0.7)
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Pixel Count')
        ax.set_title(title)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count:,}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Statistics plot saved to {save_path}")
        
        return fig
    
    def create_overlay_visualization(
        self,
        original_image: Union[str, Path, Image.Image, np.ndarray],
        colored_mask: np.ndarray,
        alpha: float = 0.5,
        title: str = "Overlay Visualization",
        save_path: Optional[Union[str, Path]] = None
    ) -> plt.Figure:
        """
        Create an overlay visualization showing segmentation on original image.
        
        Args:
            original_image: Original input image
            colored_mask: Colored segmentation mask
            alpha: Transparency level for overlay
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        # Load original image if it's a path
        if isinstance(original_image, (str, Path)):
            original_image = Image.open(original_image)
        elif isinstance(original_image, Image.Image):
            original_image = np.array(original_image)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Display original image
        ax.imshow(original_image)
        
        # Overlay segmentation mask
        ax.imshow(colored_mask, alpha=alpha)
        
        ax.set_title(title)
        ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Overlay plot saved to {save_path}")
        
        return fig
    
    def create_comprehensive_report(
        self,
        original_image: Union[str, Path, Image.Image, np.ndarray],
        segmentation_results: Dict[str, Union[np.ndarray, Dict[str, int]]],
        output_dir: Union[str, Path],
        prefix: str = "segmentation"
    ) -> List[Path]:
        """
        Create a comprehensive visualization report.
        
        Args:
            original_image: Original input image
            segmentation_results: Results from segment_and_analyze method
            output_dir: Directory to save visualizations
            prefix: Prefix for output filenames
            
        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        try:
            # Comparison plot
            comparison_path = output_dir / f"{prefix}_comparison.png"
            self.plot_segmentation_comparison(
                original_image,
                segmentation_results['mask'],
                segmentation_results['colored_mask'],
                save_path=comparison_path
            )
            saved_files.append(comparison_path)
            
            # Statistics plot
            stats_path = output_dir / f"{prefix}_statistics.png"
            self.plot_class_statistics(
                segmentation_results['statistics'],
                save_path=stats_path
            )
            saved_files.append(stats_path)
            
            # Overlay visualization
            overlay_path = output_dir / f"{prefix}_overlay.png"
            self.create_overlay_visualization(
                original_image,
                segmentation_results['colored_mask'],
                save_path=overlay_path
            )
            saved_files.append(overlay_path)
            
            logger.info(f"Comprehensive report saved to {output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to create comprehensive report: {e}")
        
        return saved_files


def create_sample_visualization() -> None:
    """Create a sample visualization for testing purposes."""
    from .segmentation_model import SegmentationModel, create_sample_image
    
    # Create sample data
    model = SegmentationModel()
    sample_image = create_sample_image()
    
    # Perform segmentation
    results = model.segment_and_analyze(sample_image)
    
    # Create visualizations
    visualizer = SegmentationVisualizer()
    
    # Save to data/outputs directory
    output_dir = Path(__file__).parent.parent / "data" / "outputs"
    visualizer.create_comprehensive_report(
        sample_image,
        results,
        output_dir,
        "sample"
    )
    
    print(f"Sample visualizations saved to {output_dir}")
