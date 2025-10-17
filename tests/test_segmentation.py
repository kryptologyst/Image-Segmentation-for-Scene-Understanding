"""
Test suite for the image segmentation project.

This module contains unit tests for the core functionality including
model loading, image processing, and visualization components.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import torch
from PIL import Image

from src.segmentation_model import SegmentationModel, create_sample_image
from src.visualization import SegmentationVisualizer
from src.config import Config


class TestSegmentationModel(unittest.TestCase):
    """Test cases for SegmentationModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model = SegmentationModel(device='cpu')
        self.sample_image = create_sample_image((256, 256))
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsNotNone(self.model.model)
        self.assertIsNotNone(self.model.preprocess)
        self.assertEqual(self.model.device, 'cpu')
    
    def test_preprocess_image_pil(self):
        """Test image preprocessing with PIL Image."""
        tensor = self.model.preprocess_image(self.sample_image)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape[0], 1)  # Batch dimension
        self.assertEqual(tensor.shape[1], 3)  # RGB channels
    
    def test_preprocess_image_path(self):
        """Test image preprocessing with file path."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            self.sample_image.save(tmp.name)
            tensor = self.model.preprocess_image(tmp.name)
            self.assertIsInstance(tensor, torch.Tensor)
            Path(tmp.name).unlink()  # Clean up
    
    def test_segment_image(self):
        """Test image segmentation."""
        mask = self.model.segment_image(self.sample_image)
        self.assertIsInstance(mask, np.ndarray)
        self.assertEqual(len(mask.shape), 2)  # 2D mask
    
    def test_decode_segmentation_mask(self):
        """Test segmentation mask decoding."""
        # Create a simple test mask
        test_mask = np.array([[0, 1, 2], [1, 0, 2]], dtype=np.uint8)
        colored_mask = self.model.decode_segmentation_mask(test_mask)
        
        self.assertIsInstance(colored_mask, np.ndarray)
        self.assertEqual(len(colored_mask.shape), 3)  # RGB channels
        self.assertEqual(colored_mask.shape[2], 3)  # 3 color channels
    
    def test_get_class_statistics(self):
        """Test class statistics generation."""
        test_mask = np.array([[0, 1, 1], [0, 0, 2]], dtype=np.uint8)
        stats = self.model.get_class_statistics(test_mask)
        
        self.assertIsInstance(stats, dict)
        self.assertIn('background', stats)
        self.assertEqual(stats['background'], 3)  # 3 background pixels
    
    def test_segment_and_analyze(self):
        """Test complete segmentation and analysis pipeline."""
        results = self.model.segment_and_analyze(self.sample_image)
        
        self.assertIn('mask', results)
        self.assertIn('colored_mask', results)
        self.assertIn('statistics', results)
        
        self.assertIsInstance(results['mask'], np.ndarray)
        self.assertIsInstance(results['colored_mask'], np.ndarray)
        self.assertIsInstance(results['statistics'], dict)


class TestSegmentationVisualizer(unittest.TestCase):
    """Test cases for SegmentationVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.visualizer = SegmentationVisualizer()
        self.sample_image = create_sample_image((256, 256))
        self.test_mask = np.random.randint(0, 5, (256, 256), dtype=np.uint8)
        self.test_colored_mask = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        self.assertIsNotNone(self.visualizer.figsize)
    
    def test_plot_segmentation_comparison(self):
        """Test segmentation comparison plotting."""
        fig = self.visualizer.plot_segmentation_comparison(
            self.sample_image,
            self.test_mask,
            self.test_colored_mask
        )
        self.assertIsNotNone(fig)
    
    def test_plot_class_statistics(self):
        """Test class statistics plotting."""
        stats = {'background': 1000, 'person': 500, 'car': 200}
        fig = self.visualizer.plot_class_statistics(stats)
        self.assertIsNotNone(fig)
    
    def test_create_overlay_visualization(self):
        """Test overlay visualization creation."""
        fig = self.visualizer.create_overlay_visualization(
            self.sample_image,
            self.test_colored_mask
        )
        self.assertIsNotNone(fig)


class TestConfig(unittest.TestCase):
    """Test cases for Config class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
    
    def test_config_initialization(self):
        """Test config initialization."""
        self.assertIsNotNone(self.config._config)
    
    def test_get_config_value(self):
        """Test getting config values."""
        device = self.config.get('model.device')
        self.assertIsNotNone(device)
    
    def test_set_config_value(self):
        """Test setting config values."""
        self.config.set('test.value', 'test')
        value = self.config.get('test.value')
        self.assertEqual(value, 'test')
    
    def test_get_nonexistent_value(self):
        """Test getting nonexistent config value."""
        value = self.config.get('nonexistent.key', 'default')
        self.assertEqual(value, 'default')


class TestSampleImageGeneration(unittest.TestCase):
    """Test cases for sample image generation."""
    
    def test_create_sample_image(self):
        """Test sample image creation."""
        image = create_sample_image((512, 512))
        
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (512, 512))
        self.assertEqual(image.mode, 'RGB')


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model = SegmentationModel(device='cpu')
        self.visualizer = SegmentationVisualizer()
        self.sample_image = create_sample_image((256, 256))
    
    def test_complete_pipeline(self):
        """Test the complete segmentation pipeline."""
        # Perform segmentation
        results = self.model.segment_and_analyze(self.sample_image)
        
        # Create visualizations
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            saved_files = self.visualizer.create_comprehensive_report(
                self.sample_image,
                results,
                temp_path,
                'test'
            )
            
            # Check that files were created
            self.assertGreater(len(saved_files), 0)
            for file_path in saved_files:
                self.assertTrue(file_path.exists())


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
