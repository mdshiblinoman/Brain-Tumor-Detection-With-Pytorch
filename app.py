import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        color: white;
        margin-bottom: 30px;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.5em;
    }
    .main-header p {
        margin: 10px 0 0 0;
        opacity: 0.9;
    }
    .result-box {
        padding: 25px;
        border-radius: 15px;
        margin: 20px 0;
        text-align: center;
    }
    .tumor-detected {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);
        color: white;
    }
    .no-tumor {
        background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
        color: white;
    }
    .info-card {
        background: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #667eea;
    }
    .prob-bar {
        background: #e9ecef;
        border-radius: 10px;
        height: 25px;
        margin: 5px 0;
        overflow: hidden;
    }
    .prob-fill {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 100%;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 10px;
        color: white;
        font-weight: bold;
        font-size: 12px;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 15px 30px;
        border-radius: 10px;
        font-size: 1.1em;
        font-weight: 600;
        width: 100%;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #666;
        border-top: 1px solid #eee;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
IMAGE_SIZE = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class labels
unique_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']
num_classes = len(unique_labels)

# Transform for inference
inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@st.cache_resource
def load_model():
    """Load the trained model"""
    model_path = 'model.pth'
    
    if not os.path.exists(model_path):
        return None
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # Recreate model architecture
        base_model = models.vgg16(weights=None)
        base_model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        base_model.load_state_dict(checkpoint['model_state_dict'])
        base_model.to(device)
        base_model.eval()
        
        return base_model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def predict(model, image):
    """Make prediction on an image"""
    # Preprocess image
    img = image.convert('RGB')
    img_tensor = inference_transform(img).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)
        
        predicted_idx = predicted_idx.item()
        confidence = confidence.item()
    
    # Get all probabilities
    all_probs = probabilities[0].cpu().numpy()
    class_probs = {unique_labels[i]: float(all_probs[i]) * 100 for i in range(num_classes)}
    
    # Get result
    predicted_label = unique_labels[predicted_idx]
    
    return {
        'label': predicted_label,
        'confidence': confidence * 100,
        'probabilities': class_probs
    }

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🧠 Brain Tumor Detection</h1>
        <p>Upload an MRI scan to detect brain tumors using AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    
    if model is None:
        st.warning("⚠️ Model not found. Please train the model first using the Jupyter notebook.")
        st.info("Run `brain-tumour-detection.ipynb` to train and save the model as `model.pth`")
    
    # File uploader
    st.markdown("### 📁 Upload MRI Image")
    uploaded_file = st.file_uploader(
        "Drag and drop or click to upload",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a brain MRI scan image"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📷 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Analysis")
            
            if model is not None:
                # Analyze button
                if st.button("🔍 Analyze Image", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        result = predict(model, image)
                    
                    # Display result
                    if result['label'] == 'notumor':
                        st.markdown("""
                        <div class="result-box no-tumor">
                            <h2>✅ No Tumor Detected</h2>
                            <p>The analysis shows no signs of brain tumor</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-box tumor-detected">
                            <h2>⚠️ Tumor Detected</h2>
                            <p>Type: <strong>{result['label'].capitalize()}</strong></p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Confidence
                    st.markdown(f"**Confidence:** {result['confidence']:.2f}%")
                    st.progress(result['confidence'] / 100)
                    
                    # Detailed probabilities
                    st.markdown("---")
                    st.markdown("### 📈 Detailed Probabilities")
                    
                    # Sort by probability
                    sorted_probs = sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True)
                    
                    for label, prob in sorted_probs:
                        display_name = "No Tumor" if label == 'notumor' else label.capitalize()
                        col_a, col_b = st.columns([3, 1])
                        with col_a:
                            st.progress(prob / 100)
                        with col_b:
                            st.write(f"**{display_name}**: {prob:.2f}%")
            else:
                st.error("Model not loaded. Cannot analyze image.")
    
    # Information section
    st.markdown("---")
    st.markdown("### ℹ️ About This System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>🎯 Accurate Detection</h4>
            <p>AI-powered model trained on thousands of MRI scans</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>⚡ Fast Analysis</h4>
            <p>Get results in seconds with deep learning</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>🔬 4 Tumor Types</h4>
            <p>Detects glioma, meningioma, pituitary, or no tumor</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>⚕️ This is a research tool. Always consult with medical professionals for diagnosis.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
