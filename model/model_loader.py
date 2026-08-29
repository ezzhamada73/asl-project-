"""
ASL Deep Learning Model Loader & Inference Module
Provides cached loading for TensorFlow/Keras model weights and preprocessing tools.
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
import streamlit as st
from typing import List, Dict, Any, Tuple
import sys

# Ensure parent directory is accessible for utils import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.labels import ASL_CLASSES, get_class_description


@st.cache_resource(show_spinner=False)
def load_asl_model(model_path: str) -> tf.keras.Model:
    """
    Loads and caches the trained Keras model from disk.
    Uses @st.cache_resource to prevent re-loading weights on Streamlit reruns.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights file not found at '{model_path}'")
    
    # Load model architecture and trained weights
    model = tf.keras.models.load_model(model_path, compile=False)
    return model


def preprocess_image(image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocesses a PIL image for model inference:
    1. Converts image to RGB mode.
    2. Resizes image to target resolution (224x224).
    3. Converts image to numpy array (float32).
    4. Expands batch dimension to (1, 224, 224, 3).
    5. Applies EfficientNet preprocessing normalization function.
    """
    rgb_img = image.convert("RGB")
    resized_img = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
    img_array = np.array(resized_img, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    preprocessed_batch = preprocess_input(img_batch)
    return preprocessed_batch


def predict_asl(model: tf.keras.Model, preprocessed_batch: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Runs model inference on preprocessed image batch and returns top-k predictions.
    """
    predictions = model.predict(preprocessed_batch, verbose=0)[0]
    
    # Apply softmax if logits were output (our model ends with softmax layer)
    # Ensure numeric stability
    scores = predictions.astype(np.float64)
    
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for rank, idx in enumerate(top_indices, start=1):
        label = ASL_CLASSES[idx] if idx < len(ASL_CLASSES) else f"Class_{idx}"
        confidence = float(scores[idx])
        percentage = confidence * 100.0
        description = get_class_description(label)
        
        results.append({
            "rank": rank,
            "class_index": int(idx),
            "label": label,
            "confidence": confidence,
            "percentage": percentage,
            "description": description
        })
        
    return results
