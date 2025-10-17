"""
Streamlit web application for image segmentation.

This module provides a user-friendly web interface for uploading images
and performing semantic segmentation with visualization of results.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image

from .segmentation_model import SegmentationModel
from .visualization import SegmentationVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Image Segmentation for Scene Understanding",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #0d5a8a;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model() -> SegmentationModel:
    """Load the segmentation model (cached for performance)."""
    return SegmentationModel()


def main() -> None:
    """Main Streamlit application."""
    # Header
    st.markdown('<h1 class="main-header">🖼️ Image Segmentation for Scene Understanding</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This application uses DeepLabV3 with ResNet-101 to perform semantic segmentation,
    identifying and classifying different objects and regions in images for scene understanding.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Device selection
        device_options = {
            "Auto": "auto",
            "CPU": "cpu",
            "GPU (if available)": "cuda"
        }
        selected_device = st.selectbox(
            "Select device:",
            options=list(device_options.keys()),
            index=0
        )
        
        # Visualization options
        st.header("📊 Visualization Options")
        show_overlay = st.checkbox("Show overlay visualization", value=True)
        show_statistics = st.checkbox("Show class statistics", value=True)
        overlay_alpha = st.slider("Overlay transparency", 0.0, 1.0, 0.5, 0.1)
        
        # Sample image option
        st.header("🎨 Sample Images")
        if st.button("Generate Sample Image"):
            st.session_state.generate_sample = True
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Upload an image to perform semantic segmentation"
        )
        
        # Sample image generation
        if st.session_state.get('generate_sample', False):
            st.session_state.generate_sample = False
            with st.spinner("Generating sample image..."):
                from .segmentation_model import create_sample_image
                sample_image = create_sample_image()
                
                # Convert PIL image to bytes for download
                import io
                img_buffer = io.BytesIO()
                sample_image.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                st.download_button(
                    label="Download Sample Image",
                    data=img_buffer.getvalue(),
                    file_name="sample_image.png",
                    mime="image/png"
                )
                
                # Display sample image
                st.image(sample_image, caption="Generated Sample Image", use_column_width=True)
    
    with col2:
        st.header("🔍 Results")
        
        if uploaded_file is not None:
            # Process uploaded image
            try:
                # Load model
                with st.spinner("Loading model..."):
                    model = load_model()
                
                # Process image
                with st.spinner("Processing image..."):
                    # Convert uploaded file to PIL Image
                    image = Image.open(uploaded_file).convert('RGB')
                    
                    # Perform segmentation
                    results = model.segment_and_analyze(image)
                
                # Display results
                st.success("Segmentation completed successfully!")
                
                # Create visualizer
                visualizer = SegmentationVisualizer()
                
                # Display comparison
                fig = visualizer.plot_segmentation_comparison(
                    image,
                    results['mask'],
                    results['colored_mask'],
                    title="Segmentation Results"
                )
                st.pyplot(fig)
                
                # Display overlay if requested
                if show_overlay:
                    st.subheader("Overlay Visualization")
                    overlay_fig = visualizer.create_overlay_visualization(
                        image,
                        results['colored_mask'],
                        alpha=overlay_alpha,
                        title="Segmentation Overlay"
                    )
                    st.pyplot(overlay_fig)
                
                # Display statistics if requested
                if show_statistics:
                    st.subheader("Class Statistics")
                    stats_fig = visualizer.plot_class_statistics(
                        results['statistics'],
                        title="Detected Classes"
                    )
                    st.pyplot(stats_fig)
                    
                    # Display statistics as metrics
                    st.subheader("Key Metrics")
                    col_a, col_b, col_c = st.columns(3)
                    
                    total_classes = len(results['statistics'])
                    total_pixels = sum(results['statistics'].values())
                    most_common = max(results['statistics'].items(), key=lambda x: x[1])
                    
                    with col_a:
                        st.metric("Classes Detected", total_classes)
                    with col_b:
                        st.metric("Total Pixels", f"{total_pixels:,}")
                    with col_c:
                        st.metric("Most Common", most_common[0], f"{most_common[1]:,} pixels")
                
                # Download results
                st.subheader("📥 Download Results")
                
                # Save results to temporary files
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_path = Path(temp_dir)
                    
                    # Save original image
                    original_path = temp_path / "original.png"
                    image.save(original_path)
                    
                    # Save segmentation mask
                    mask_path = temp_path / "segmentation_mask.png"
                    mask_image = Image.fromarray(results['mask'].astype(np.uint8))
                    mask_image.save(mask_path)
                    
                    # Save colored mask
                    colored_path = temp_path / "colored_segmentation.png"
                    colored_image = Image.fromarray(results['colored_mask'])
                    colored_image.save(colored_path)
                    
                    # Create download buttons
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        with open(original_path, "rb") as f:
                            st.download_button(
                                "Download Original",
                                f.read(),
                                file_name="original.png",
                                mime="image/png"
                            )
                    
                    with col2:
                        with open(mask_path, "rb") as f:
                            st.download_button(
                                "Download Mask",
                                f.read(),
                                file_name="segmentation_mask.png",
                                mime="image/png"
                            )
                    
                    with col3:
                        with open(colored_path, "rb") as f:
                            st.download_button(
                                "Download Colored",
                                f.read(),
                                file_name="colored_segmentation.png",
                                mime="image/png"
                            )
                
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
                logger.error(f"Error in Streamlit app: {e}")
        
        else:
            st.info("Please upload an image to see segmentation results.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with Streamlit • Powered by PyTorch and DeepLabV3</p>
        <p>This application performs semantic segmentation for scene understanding tasks.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
