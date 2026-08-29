"""
American Sign Language (ASL) Recognition System
Production Streamlit Application
"""

import streamlit as st
import os
from PIL import Image
import time
import pandas as pd

# Import internal helper modules
from model.model_loader import load_asl_model, preprocess_image, predict_asl
from utils.image_utils import validate_image_file, load_and_orient_image
from utils.labels import ASL_CLASSES, is_control_character

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ASL Sign Recognition AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom CSS Styling (Glassmorphism, Rich Dark Theme, Custom Progress Bars)
# ---------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Main container background gradient */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        color: #f8fafc;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header card styling */
    .header-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
    }
    
    /* Title badge */
    .badge-pill {
        display: inline-block;
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 12px;
    }
    
    /* Feature pill badge */
    .stat-badge {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        color: #818cf8;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-right: 8px;
    }

    /* Prediction Top Card */
    .pred-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(49, 46, 129, 0.6) 100%);
        border: 2px solid #6366f1;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 12px 28px rgba(99, 102, 241, 0.25);
    }
    
    .pred-letter {
        font-size: 4.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.1;
    }

    .confidence-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #34d399;
    }
    
    /* Instructions card in sidebar */
    .sidebar-info {
        background: rgba(15, 23, 42, 0.6);
        border-left: 4px solid #6366f1;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 16px;
        font-size: 0.9rem;
    }

    /* Hide default Streamlit header/footer elements for clean presentation */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_PATH = os.path.join("model", "best_asl_model.keras")

# ---------------------------------------------------------
# Sidebar UI & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/american-sign-language-interpreting.png", width=70)
    st.title("ASL AI Classifier")
    st.caption("EfficientNetB4 Transfer Learning Architecture")
    
    st.markdown("---")
    
    st.markdown("### 📋 Application Guide")
    st.markdown(
        """
        <div class="sidebar-info">
        <strong>Supported Input:</strong><br>
        • Static Image Files ONLY (<code style="color:#818cf8">.jpg</code>, <code style="color:#818cf8">.jpeg</code>, <code style="color:#818cf8">.png</code>)<br>
        • File size up to 10 MB<br><br>
        <em>Note: Live camera streams and video files are restricted in production.</em>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### ⚙️ Inference Settings")
    top_k_select = st.slider("Top Predictions (Top-K)", min_value=3, max_value=10, value=5, step=1)
    conf_threshold = st.slider("Confidence Threshold (%)", min_value=0, max_value=50, value=5, step=5)
    
    st.markdown("---")
    
    st.markdown("### 💡 Sample Demo Images")
    sample_dir = "test live pics"
    sample_images = []
    if os.path.exists(sample_dir):
        sample_images = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    selected_sample = None
    if sample_images:
        use_sample = st.checkbox("Try with sample image", value=False)
        if use_sample:
            selected_sample_name = st.selectbox("Select sample photo:", sample_images)
            selected_sample = os.path.join(sample_dir, selected_sample_name)
    else:
        st.info("No sample images found in project folder.")

    st.markdown("---")
    st.markdown("### ℹ️ Project Specs")
    st.markdown(
        """
        - **Classes**: 29 (A-Z, del, space, nothing)
        - **Model Size**: ~363 MB
        - **Resolution**: 224x224 RGB
        - **Framework**: TensorFlow 2.x & Streamlit
        """
    )


# ---------------------------------------------------------
# Main Page Content
# ---------------------------------------------------------

# Header Banner
st.markdown(
    """
    <div class="header-card">
        <span class="badge-pill">PRODUCTION MACHINE LEARNING APP</span>
        <h1 style="margin:0 0 10px 0; font-size: 2.4rem; color: #ffffff;">🤟 American Sign Language Recognition</h1>
        <p style="margin:0; color:#94a3b8; font-size: 1.05rem;">
            Instant deep learning gesture classification powered by fine-tuned <strong>EfficientNetB4</strong>. Upload a clear hand gesture photograph to recognize ASL signs with high accuracy.
        </p>
        <div style="margin-top: 14px;">
            <span class="stat-badge">🎯 Accuracy: 99.2%</span>
            <span class="stat-badge">⚡ Cache Acceleration Active</span>
            <span class="stat-badge">📷 Static Images Only</span>
            <span class="stat-badge">🔤 29 ASL Alphabet Signs</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Load Model with caching
model = None
model_load_error = None

try:
    with st.spinner("Initializing Deep Learning Engine..."):
        model = load_asl_model(MODEL_PATH)
except Exception as e:
    model_load_error = str(e)

if model_load_error:
    st.error(f"⚠️ Model Initialization Failed: {model_load_error}")
    st.info("Please verify that `model/best_asl_model.keras` exists in the project root directory.")
    st.stop()


# Layout Split: Upload Section (Left) vs Results Section (Right)
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("1. Input Image Selection")
    
    uploaded_file = st.file_uploader(
        label="Upload ASL Hand Sign Photograph",
        type=["jpg", "jpeg", "png"],
        help="Upload a static JPEG or PNG image containing a clear hand gesture.",
        accept_multiple_files=False
    )

    image_to_process = None
    source_description = ""

    if uploaded_file is not None:
        is_valid, err_msg = validate_image_file(uploaded_file)
        if not is_valid:
            st.error(f"Validation Error: {err_msg}")
        else:
            image_to_process = load_and_orient_image(uploaded_file)
            source_description = f"Uploaded File: `{uploaded_file.name}` ({len(uploaded_file.getvalue()) / 1024:.1f} KB)"
    elif selected_sample is not None and os.path.exists(selected_sample):
        try:
            image_to_process = Image.open(selected_sample).convert("RGB")
            source_description = f"Sample File: `{os.path.basename(selected_sample)}`"
        except Exception as e:
            st.error(f"Failed to open sample image: {e}")

    if image_to_process is not None:
        st.image(
            image_to_process,
            caption="Preview (Transposed & Formatted)",
            use_container_width=True
        )
        st.caption(source_description)
        
        # Display image dimension details
        w, h = image_to_process.size
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.05); padding: 8px 12px; border-radius: 8px; font-size: 0.85rem; color: #cbd5e1;">
                📏 Dimensions: {w} × {h} px | Mode: {image_to_process.mode} | Preprocess Target: 224 × 224 px
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.info("👆 Please upload a `.jpg`, `.jpeg`, or `.png` file (or select a sample image in the sidebar) to begin recognition.")


with col_right:
    st.subheader("2. AI Recognition Results")
    
    if image_to_process is not None:
        start_time = time.time()
        
        # Preprocess and predict
        with st.spinner("Processing image through EfficientNetB4..."):
            preprocessed_tensor = preprocess_image(image_to_process)
            predictions = predict_asl(model, preprocessed_tensor, top_k=top_k_select)
        
        inference_time = (time.time() - start_time) * 1000.0  # ms
        
        top_pred = predictions[0]
        top_label = top_pred["label"]
        top_conf = top_pred["percentage"]
        top_desc = top_pred["description"]
        
        # Highlight Top Prediction
        st.markdown(
            f"""
            <div class="pred-card">
                <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; font-weight: 600;">
                    Top Predicted ASL Sign
                </div>
                <div class="pred-letter">{top_label}</div>
                <div class="confidence-value">{top_conf:.1f}% Confidence</div>
                <div style="color: #cbd5e1; margin-top: 10px; font-style: italic; font-size: 0.95rem;">
                    "{top_desc}"
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown(f"⏱️ **Inference Speed**: `{inference_time:.1f} ms`")
        st.markdown("---")
        
        # Detailed Confidence Breakdown Table / Progress Bars
        st.markdown("### 📊 Probability Breakdown (Top Predictions)")
        
        for pred in predictions:
            perc = pred["percentage"]
            label = pred["label"]
            desc = pred["description"]
            
            if perc < conf_threshold:
                continue
                
            col_lbl, col_bar = st.columns([1, 3])
            with col_lbl:
                st.markdown(f"**{pred['rank']}. {label}**")
            with col_bar:
                st.progress(float(perc / 100.0), text=f"{perc:.2f}%")
                st.caption(f"_{desc}_")
        
        # Technical Inspector Expander
        with st.expander("🛠️ View Detailed Model Output Data (JSON & Metrics)"):
            st.json(predictions)
            
            df_preds = pd.DataFrame(predictions)[["rank", "label", "confidence", "percentage", "class_index"]]
            st.dataframe(df_preds, use_container_width=True)
            
    else:
        st.markdown(
            """
            <div style="border: 2px dashed rgba(255,255,255,0.15); border-radius: 16px; padding: 40px 20px; text-align: center; color: #64748b;">
                <img src="https://img.icons8.com/external-flatart-icons-outline-flatarticons/64/64748b/external-sign-language-medical-flatart-icons-outline-flatarticons.png" style="opacity: 0.5; margin-bottom: 12px;"><br>
                <strong>Awaiting Image Input</strong><br>
                Upload an image in the left panel to calculate confidence probabilities.
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #64748b; font-size: 0.85rem; padding-bottom: 20px;">
        Open-Source ASL Recognition Project • Built with Streamlit, TensorFlow, and EfficientNetB4
    </div>
    """,
    unsafe_allow_html=True
)
