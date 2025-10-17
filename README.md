# Image Segmentation for Scene Understanding

A production-ready implementation of semantic image segmentation using DeepLabV3 with ResNet-101 backbone for scene understanding tasks. This project provides both programmatic and interactive interfaces for performing pixel-level classification of images.

## Features

- **Modern Architecture**: Uses the latest PyTorch and torchvision APIs with proper type hints and error handling
- **Multiple Interfaces**: Command-line interface, Streamlit web app, and Python API
- **Comprehensive Visualization**: Side-by-side comparisons, overlay visualizations, and statistical analysis
- **Production Ready**: Logging, configuration management, testing, and proper project structure
- **Extensible**: Clean, modular design that's easy to extend and customize

## Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Image-Segmentation-for-Scene-Understanding.git
   cd Image-Segmentation-for-Scene-Understanding
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the demo:**
   ```bash
   python main.py
   ```

### Web Interface

Launch the interactive Streamlit web application:

```bash
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8501` to upload images and see segmentation results in real-time.

### Command Line Interface

Process images from the command line:

```bash
# Process a single image
python -m src.cli --input image.jpg --output results/

# Process multiple images in a directory
python -m src.cli --input images/ --output results/ --batch

# Generate and process a sample image
python -m src.cli --sample --output results/

# Process with custom options
python -m src.cli --input image.jpg --output results/ --device cuda --overlay --stats
```

## 📁 Project Structure

```
image-segmentation-scene-understanding/
├── src/                          # Source code
│   ├── segmentation_model.py     # Core segmentation model
│   ├── visualization.py          # Visualization utilities
│   ├── config.py                 # Configuration management
│   └── cli.py                    # Command-line interface
├── web_app/                      # Web application
│   └── app.py                    # Streamlit app
├── tests/                        # Test suite
│   └── test_segmentation.py     # Unit tests
├── config/                       # Configuration files
│   └── config.yaml              # Default configuration
├── data/                         # Data directory
│   ├── outputs/                  # Generated results
│   └── samples/                  # Sample images
├── main.py                       # Main entry point
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🔧 Configuration

The project uses YAML configuration files for easy customization. Edit `config/config.yaml` to modify:

- Model settings (device, weights, input size)
- Preprocessing parameters
- Visualization options
- Logging configuration
- Web app settings

Example configuration:

```yaml
model:
  device: auto  # auto, cuda, cpu
  weights: COCO_WITH_VOC_LABELS_V1
  input_size: [520, 520]

visualization:
  figure_size: [12, 6]
  save_results: true
  output_dir: data/outputs

web_app:
  port: 8501
  host: localhost
  title: "Image Segmentation for Scene Understanding"
```

## Testing

Run the test suite to ensure everything works correctly:

```bash
python -m pytest tests/ -v
```

Or run specific test modules:

```bash
python tests/test_segmentation.py
```

## Usage Examples

### Python API

```python
from src.segmentation_model import SegmentationModel
from src.visualization import SegmentationVisualizer

# Initialize model
model = SegmentationModel(device='cuda')  # or 'cpu'

# Process an image
results = model.segment_and_analyze('path/to/image.jpg')

# Create visualizations
visualizer = SegmentationVisualizer()
visualizer.create_comprehensive_report(
    'path/to/image.jpg',
    results,
    'output/directory',
    'prefix'
)

# Access results
print(f"Classes detected: {len(results['statistics'])}")
print(f"Most common class: {max(results['statistics'].items(), key=lambda x: x[1])}")
```

### Batch Processing

```python
from pathlib import Path
from src.segmentation_model import SegmentationModel

model = SegmentationModel()
input_dir = Path('input_images/')
output_dir = Path('results/')

for image_path in input_dir.glob('*.jpg'):
    results = model.segment_and_analyze(image_path)
    # Process results...
```

## Supported Classes

The model recognizes 21 Pascal VOC classes:

- **Background**: sky, ground, walls
- **Vehicles**: car, bus, motorbike, bicycle, train, boat, aeroplane
- **People**: person
- **Animals**: bird, cat, dog, cow, horse, sheep
- **Objects**: bottle, chair, dining table, sofa, tv/monitor, potted plant

## Model Details

- **Architecture**: DeepLabV3 with ResNet-101 backbone
- **Training Data**: COCO dataset with Pascal VOC labels
- **Input Size**: 520×520 pixels
- **Output**: 21-class semantic segmentation mask
- **Device Support**: CPU and CUDA (GPU)

## 🛠️ Development

### Adding New Features

1. **New Visualization Types**: Extend `SegmentationVisualizer` class
2. **Custom Models**: Modify `SegmentationModel` to support different architectures
3. **Additional Interfaces**: Create new modules in the `src/` directory

### Code Style

The project follows modern Python best practices:

- **Type Hints**: All functions have proper type annotations
- **Docstrings**: Google-style docstrings for all public methods
- **PEP 8**: Code follows Python style guidelines
- **Logging**: Comprehensive logging throughout the application
- **Error Handling**: Proper exception handling and user-friendly error messages

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## Performance

- **CPU**: ~2-5 seconds per image (depending on hardware)
- **GPU**: ~0.5-1 second per image (with CUDA support)
- **Memory**: ~2-4 GB RAM usage during processing
- **Model Size**: ~233 MB (pre-trained weights)

## 🔧 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Use `device='cpu'` or reduce image size
2. **Model Loading Errors**: Ensure torchvision version >= 0.15.0
3. **Import Errors**: Check that all dependencies are installed

### Getting Help

- Check the logs for detailed error messages
- Run tests to verify installation
- Ensure all dependencies are correctly installed
- Check PyTorch CUDA compatibility if using GPU

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **PyTorch Team**: For the excellent deep learning framework
- **Torchvision**: For pre-trained models and utilities
- **COCO Dataset**: For training data
- **Pascal VOC**: For class definitions and evaluation metrics

## Future Enhancements

- [ ] Support for additional model architectures (U-Net, PSPNet)
- [ ] Real-time video segmentation
- [ ] Custom dataset training capabilities
- [ ] Advanced visualization features (3D, interactive)
- [ ] Model quantization for mobile deployment
- [ ] Integration with cloud services (AWS, GCP, Azure)

 
# Image-Segmentation-for-Scene-Understanding
