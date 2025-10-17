#!/bin/bash

# Demo script for Image Segmentation for Scene Understanding
# This script demonstrates how to run the different interfaces

echo "🖼️  Image Segmentation for Scene Understanding - Demo"
echo "=================================================="
echo ""

echo "📋 Available interfaces:"
echo "1. Main script (generates sample and processes it)"
echo "2. Command-line interface (CLI)"
echo "3. Streamlit web application"
echo "4. Run tests"
echo ""

read -p "Select an option (1-4): " choice

case $choice in
    1)
        echo "🚀 Running main script..."
        python3 main.py
        ;;
    2)
        echo "🔧 Running CLI interface..."
        echo "Available commands:"
        echo "  python3 -m src.cli --sample --output data/outputs"
        echo "  python3 -m src.cli --input image.jpg --output results/"
        echo "  python3 -m src.cli --input images/ --output results/ --batch"
        echo ""
        read -p "Enter CLI command: " cli_command
        eval $cli_command
        ;;
    3)
        echo "🌐 Starting Streamlit web application..."
        echo "The app will open in your browser at http://localhost:8501"
        streamlit run web_app/app.py
        ;;
    4)
        echo "🧪 Running test suite..."
        python3 -m pytest tests/ -v
        ;;
    *)
        echo "❌ Invalid option. Please select 1-4."
        ;;
esac

echo ""
echo "✅ Demo completed!"
