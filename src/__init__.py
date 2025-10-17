"""
Image Segmentation for Scene Understanding

A modern implementation of semantic image segmentation using DeepLabV3
with ResNet-101 backbone for scene understanding tasks.
"""

__version__ = "1.0.0"
__author__ = "AI Projects"
__email__ = "ai@projects.com"

from .segmentation_model import SegmentationModel, create_sample_image
from .visualization import SegmentationVisualizer
from .config import Config

__all__ = [
    'SegmentationModel',
    'create_sample_image',
    'SegmentationVisualizer',
    'Config'
]
