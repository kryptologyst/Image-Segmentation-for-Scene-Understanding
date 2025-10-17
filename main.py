"""
Main entry point for the image segmentation project.

This module provides a simple interface to run the segmentation pipeline
and serves as the main entry point for the application.
"""

import logging
import sys
from pathlib import Path

from src.segmentation_model import SegmentationModel, create_sample_image
from src.visualization import SegmentationVisualizer
from src.config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to run the segmentation pipeline."""
    try:
        # Load configuration
        config = Config()
        
        # Initialize model and visualizer
        logger.info("Initializing segmentation model...")
        model = SegmentationModel()
        visualizer = SegmentationVisualizer()
        
        # Create sample image
        logger.info("Creating sample image...")
        sample_image = create_sample_image()
        
        # Perform segmentation
        logger.info("Performing segmentation...")
        results = model.segment_and_analyze(sample_image)
        
        # Create output directory
        output_dir = Path("data/outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save sample image
        sample_path = output_dir / "sample_image.png"
        sample_image.save(sample_path)
        logger.info(f"Sample image saved to {sample_path}")
        
        # Create visualizations
        logger.info("Creating visualizations...")
        saved_files = visualizer.create_comprehensive_report(
            sample_image,
            results,
            output_dir,
            "sample"
        )
        
        # Print results
        print("\n" + "="*60)
        print("🎉 IMAGE SEGMENTATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📊 Classes detected: {len(results['statistics'])}")
        print(f"📁 Results saved to: {output_dir}")
        print("\n📈 Class Statistics:")
        for class_name, count in sorted(results['statistics'].items(), 
                                      key=lambda x: x[1], reverse=True):
            print(f"  {class_name}: {count:,} pixels")
        
        print(f"\n📁 Generated files:")
        for file_path in saved_files:
            print(f"  - {file_path.name}")
        
        print("\n🚀 To run the web interface:")
        print("  streamlit run web_app/app.py")
        print("\n🔧 To run from command line:")
        print("  python -m src.cli --sample --output data/outputs")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
