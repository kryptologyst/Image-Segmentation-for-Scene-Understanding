"""
Image Segmentation for Scene Understanding

This module provides a modern, type-safe implementation of semantic image segmentation
using DeepLabV3 with ResNet-101 backbone for scene understanding tasks.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SegmentationModel:
    """
    A modern semantic segmentation model wrapper using DeepLabV3 with ResNet-101.
    
    This class provides a clean interface for loading pre-trained models,
    preprocessing images, and performing semantic segmentation with proper
    type hints and error handling.
    """
    
    # Pascal VOC class names and colors for visualization
    VOC_CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
        'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse',
        'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor'
    ]
    
    VOC_COLORS = np.array([
        (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128),
        (128, 0, 128), (0, 128, 128), (128, 128, 128), (64, 0, 0), (192, 0, 0),
        (64, 128, 0), (192, 128, 0), (64, 0, 128), (192, 0, 128), (64, 128, 128),
        (192, 128, 128), (0, 64, 0), (128, 64, 0), (0, 192, 0), (128, 192, 0),
        (0, 64, 128)
    ], dtype=np.uint8)
    
    def __init__(self, device: Optional[str] = None) -> None:
        """
        Initialize the segmentation model.
        
        Args:
            device: Device to run the model on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model: Optional[nn.Module] = None
        self.preprocess: Optional[transforms.Compose] = None
        
        logger.info(f"Initializing SegmentationModel on device: {self.device}")
        self._load_model()
        self._setup_preprocessing()
    
    def _load_model(self) -> None:
        """Load the pre-trained DeepLabV3 model with ResNet-101 backbone."""
        try:
            # Use the modern weights parameter instead of deprecated pretrained
            weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
            self.model = models.segmentation.deeplabv3_resnet101(weights=weights)
            self.model.eval()
            self.model.to(self.device)
            logger.info("Successfully loaded DeepLabV3 ResNet-101 model")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _setup_preprocessing(self) -> None:
        """Setup image preprocessing pipeline."""
        weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
        self.preprocess = weights.transforms()
        logger.info("Preprocessing pipeline configured")
    
    def preprocess_image(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """
        Preprocess an image for model inference.
        
        Args:
            image: Input image as file path, Path object, or PIL Image
            
        Returns:
            Preprocessed tensor ready for model inference
            
        Raises:
            ValueError: If image cannot be loaded or processed
        """
        try:
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert('RGB')
            elif not isinstance(image, Image.Image):
                raise ValueError("Image must be a file path, Path object, or PIL Image")
            
            if self.preprocess is None:
                raise RuntimeError("Preprocessing pipeline not initialized")
            
            # Apply preprocessing and add batch dimension
            tensor = self.preprocess(image)
            return tensor.unsqueeze(0).to(self.device)
            
        except Exception as e:
            logger.error(f"Failed to preprocess image: {e}")
            raise ValueError(f"Image preprocessing failed: {e}")
    
    def segment_image(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """
        Perform semantic segmentation on an image.
        
        Args:
            image: Input image as file path, Path object, or PIL Image
            
        Returns:
            Segmentation mask as numpy array with class indices
            
        Raises:
            RuntimeError: If model is not loaded or inference fails
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(image)
            
            # Perform inference
            with torch.no_grad():
                output = self.model(input_tensor)['out'][0]
                segmentation = output.argmax(0).cpu().numpy()
            
            logger.info(f"Segmentation completed. Found {len(np.unique(segmentation))} unique classes")
            return segmentation
            
        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            raise RuntimeError(f"Segmentation inference failed: {e}")
    
    def decode_segmentation_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Convert segmentation mask to colored visualization.
        
        Args:
            mask: Segmentation mask with class indices
            
        Returns:
            RGB image array for visualization
        """
        if mask.max() >= len(self.VOC_COLORS):
            logger.warning(f"Mask contains class indices beyond expected range: {mask.max()}")
        
        # Create RGB channels
        r = np.zeros_like(mask, dtype=np.uint8)
        g = np.zeros_like(mask, dtype=np.uint8)
        b = np.zeros_like(mask, dtype=np.uint8)
        
        # Map each class to its color
        for class_id in range(min(len(self.VOC_COLORS), mask.max() + 1)):
            mask_indices = mask == class_id
            r[mask_indices] = self.VOC_COLORS[class_id, 0]
            g[mask_indices] = self.VOC_COLORS[class_id, 1]
            b[mask_indices] = self.VOC_COLORS[class_id, 2]
        
        return np.stack([r, g, b], axis=2)
    
    def get_class_statistics(self, mask: np.ndarray) -> Dict[str, int]:
        """
        Get statistics about detected classes in the segmentation mask.
        
        Args:
            mask: Segmentation mask with class indices
            
        Returns:
            Dictionary mapping class names to pixel counts
        """
        unique_classes, counts = np.unique(mask, return_counts=True)
        stats = {}
        
        for class_id, count in zip(unique_classes, counts):
            if class_id < len(self.VOC_CLASSES):
                stats[self.VOC_CLASSES[class_id]] = int(count)
            else:
                stats[f'unknown_class_{class_id}'] = int(count)
        
        return stats
    
    def segment_and_analyze(self, image: Union[str, Path, Image.Image]) -> Dict[str, Union[np.ndarray, Dict[str, int]]]:
        """
        Perform segmentation and return both mask and analysis.
        
        Args:
            image: Input image as file path, Path object, or PIL Image
            
        Returns:
            Dictionary containing:
                - 'mask': Raw segmentation mask
                - 'colored_mask': Colored visualization
                - 'statistics': Class statistics
        """
        mask = self.segment_image(image)
        colored_mask = self.decode_segmentation_mask(mask)
        statistics = self.get_class_statistics(mask)
        
        return {
            'mask': mask,
            'colored_mask': colored_mask,
            'statistics': statistics
        }


def create_sample_image(size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """
    Create a synthetic sample image for testing purposes.
    
    Args:
        size: Image dimensions (width, height)
        
    Returns:
        PIL Image with synthetic content
    """
    # Create a simple synthetic scene
    img = Image.new('RGB', size, color=(135, 206, 235))  # Sky blue background
    
    # Add some simple shapes to simulate objects
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    
    # Draw a simple "road" at the bottom
    road_height = size[1] // 4
    draw.rectangle([0, size[1] - road_height, size[0], size[1]], fill=(64, 64, 64))
    
    # Draw some "buildings" (rectangles)
    building_width = size[0] // 4
    for i in range(3):
        x = i * building_width + 20
        height = np.random.randint(size[1] // 3, size[1] - road_height - 20)
        draw.rectangle([x, size[1] - road_height - height, x + building_width - 20, size[1] - road_height], 
                      fill=(139, 69, 19))
    
    # Add some "trees" (circles)
    for i in range(5):
        x = np.random.randint(0, size[0])
        y = np.random.randint(0, size[1] - road_height - 50)
        radius = np.random.randint(10, 30)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(34, 139, 34))
    
    return img
