"""
Command-line interface for image segmentation.

This module provides a CLI for batch processing images and running segmentation
from the command line with various options and configurations.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .segmentation_model import SegmentationModel
from .visualization import SegmentationVisualizer
from .config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_argument_parser() -> argparse.ArgumentParser:
    """Setup command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Image Segmentation for Scene Understanding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single image
  python -m src.cli --input image.jpg --output results/

  # Process multiple images
  python -m src.cli --input images/ --output results/ --batch

  # Generate sample image and process it
  python -m src.cli --sample --output results/

  # Process with custom device and visualization options
  python -m src.cli --input image.jpg --output results/ --device cuda --overlay --stats
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--input', '-i',
        type=Path,
        help='Input image file or directory'
    )
    input_group.add_argument(
        '--sample', '-s',
        action='store_true',
        help='Generate and process a sample image'
    )
    
    # Output options
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('data/outputs'),
        help='Output directory (default: data/outputs)'
    )
    
    # Processing options
    parser.add_argument(
        '--device',
        choices=['auto', 'cpu', 'cuda'],
        default='auto',
        help='Device to use for processing (default: auto)'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Process all images in input directory'
    )
    
    # Visualization options
    parser.add_argument(
        '--overlay',
        action='store_true',
        help='Create overlay visualization'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show class statistics'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Overlay transparency (0.0-1.0, default: 0.5)'
    )
    
    # Configuration options
    parser.add_argument(
        '--config',
        type=Path,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser


def process_single_image(
    image_path: Path,
    model: SegmentationModel,
    visualizer: SegmentationVisualizer,
    output_dir: Path,
    args: argparse.Namespace
) -> None:
    """Process a single image."""
    try:
        logger.info(f"Processing image: {image_path}")
        
        # Perform segmentation
        results = model.segment_and_analyze(image_path)
        
        # Create output filename
        output_prefix = image_path.stem
        
        # Create comprehensive report
        saved_files = visualizer.create_comprehensive_report(
            image_path,
            results,
            output_dir,
            output_prefix
        )
        
        # Print results
        print(f"\n✅ Processed: {image_path.name}")
        print(f"📊 Classes detected: {len(results['statistics'])}")
        print(f"📁 Results saved to: {output_dir}")
        
        # Show statistics if requested
        if args.stats:
            print("\n📈 Class Statistics:")
            for class_name, count in sorted(results['statistics'].items(), 
                                          key=lambda x: x[1], reverse=True):
                print(f"  {class_name}: {count:,} pixels")
        
        logger.info(f"Successfully processed {image_path}")
        
    except Exception as e:
        logger.error(f"Failed to process {image_path}: {e}")
        print(f"❌ Error processing {image_path.name}: {e}")


def process_batch_images(
    input_dir: Path,
    model: SegmentationModel,
    visualizer: SegmentationVisualizer,
    output_dir: Path,
    args: argparse.Namespace
) -> None:
    """Process multiple images in a directory."""
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in input_dir.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"❌ No image files found in {input_dir}")
        return
    
    print(f"🔍 Found {len(image_files)} image(s) to process")
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_file in image_files:
        try:
            process_single_image(image_file, model, visualizer, output_dir, args)
            successful += 1
        except Exception as e:
            logger.error(f"Failed to process {image_file}: {e}")
            failed += 1
    
    # Summary
    print(f"\n📊 Processing Summary:")
    print(f"  ✅ Successful: {successful}")
    print(f"  ❌ Failed: {failed}")
    print(f"  📁 Results saved to: {output_dir}")


def generate_and_process_sample(
    model: SegmentationModel,
    visualizer: SegmentationVisualizer,
    output_dir: Path,
    args: argparse.Namespace
) -> None:
    """Generate and process a sample image."""
    try:
        from .segmentation_model import create_sample_image
        
        logger.info("Generating sample image")
        sample_image = create_sample_image()
        
        # Save sample image
        sample_path = output_dir / "sample_image.png"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_image.save(sample_path)
        
        print(f"🎨 Generated sample image: {sample_path}")
        
        # Process the sample image
        process_single_image(sample_path, model, visualizer, output_dir, args)
        
    except Exception as e:
        logger.error(f"Failed to generate sample: {e}")
        print(f"❌ Error generating sample: {e}")


def main() -> None:
    """Main CLI function."""
    parser = setup_argument_parser()
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    config = Config(args.config)
    
    # Override config with command line arguments
    if args.device != 'auto':
        config.set('model.device', args.device)
    
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    try:
        # Initialize model and visualizer
        print("🚀 Initializing segmentation model...")
        device = config.get('model.device', 'auto')
        if device == 'auto':
            device = None
        
        model = SegmentationModel(device=device)
        visualizer = SegmentationVisualizer()
        
        print("✅ Model loaded successfully!")
        
        # Process based on input type
        if args.sample:
            generate_and_process_sample(model, visualizer, args.output, args)
        elif args.batch:
            if not args.input.is_dir():
                print("❌ Input must be a directory when using --batch")
                sys.exit(1)
            process_batch_images(args.input, model, visualizer, args.output, args)
        else:
            if not args.input.is_file():
                print("❌ Input must be a file when not using --batch")
                sys.exit(1)
            process_single_image(args.input, model, visualizer, args.output, args)
        
        print("\n🎉 Processing completed!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
