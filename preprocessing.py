import cv2
import numpy as np
import base64

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Reads an image from path and applies preprocessing steps:
    1. Resizing
    2. Denoising
    3. Contrast Enhancement
    4. Normalization
    Returns the normalized image array ready for model prediction.
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    # 1. Resize
    img_resized = cv2.resize(img, target_size)
    
    # 2. Denoising (Gaussian Blur)
    img_denoised = cv2.GaussianBlur(img_resized, (5, 5), 0)
    
    # 3. Contrast Enhancement (CLAHE on LAB color space)
    lab = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    img_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # 4. Normalize for deep learning
    img_normalized = img_enhanced.astype('float32') / 255.0
    
    # Expand dimensions to match model expected input shape (1, 224, 224, 3)
    img_expanded = np.expand_dims(img_normalized, axis=0)
    
    return img_expanded

def get_visualization_images(image_path):
    """
    Returns base64 encoded images of preprocessing steps for UI visualization.
    """
    img = cv2.imread(image_path)
    if img is None:
        return {}
        
    # Resize for UI visualization (preserve aspect ratio somewhat)
    img = cv2.resize(img, (400, 200))
    
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Edges (Feature Extraction - Watermark/Thread regions)
    edges = cv2.Canny(gray, 100, 200)
    
    # Enhanced (Contrast)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    def encode_img(image):
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')
        
    return {
        'original': encode_img(img),
        'grayscale': encode_img(gray),
        'edges': encode_img(edges),
        'enhanced': encode_img(enhanced)
    }
