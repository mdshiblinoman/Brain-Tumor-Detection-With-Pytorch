# Brain Tumor Detection Web Application

A web-based application for detecting brain tumors from MRI scans using deep learning and Streamlit.

## Features

- Upload MRI brain scan images
- AI-powered tumor detection using VGG16 model
- Detects 4 types: Glioma, Meningioma, Pituitary, or No Tumor
- Beautiful and intuitive web interface
- Real-time predictions with confidence scores

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Train the model using the Jupyter notebook (`brain-tumour-detection.ipynb`) to generate `model.pth`

## Running the Application

Start the Streamlit server:
```bash
streamlit run app.py
```

The application will be available at: `http://localhost:8501`

## Usage

1. Open your web browser and navigate to `http://localhost:8501`
2. Upload an MRI brain scan image (drag & drop or click to browse)
3. Click "Analyze Image"
4. View the results showing tumor type and confidence

## Project Structure

```
.
├── app.py                          # Streamlit web application
├── brain-tumour-detection.ipynb   # Training notebook
├── model.pth                       # Trained model file (generated)
├── requirements.txt                # Python dependencies
└── TestFile/                      # Sample test images
```

## Model Information

- Architecture: VGG16 (transfer learning)
- Input size: 128x128 RGB images
- Classes: Glioma, Meningioma, No Tumor, Pituitary
- Framework: PyTorch

## Note

This is a research/educational tool. Always consult with medical professionals for actual diagnosis.
# Brain-Tumor-Detection-With-Pytorch
