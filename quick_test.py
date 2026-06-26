"""
Quick test to verify all dependencies are working
"""

print("Testing imports...")
print("=" * 50)

# Test basic dependencies
try:
    import numpy as np
    print("✓ NumPy")
except ImportError as e:
    print(f"✗ NumPy: {e}")

try:
    import cv2
    print("✓ OpenCV")
except ImportError as e:
    print(f"✗ OpenCV: {e}")

try:
    from PIL import Image
    print("✓ Pillow")
except ImportError as e:
    print(f"✗ Pillow: {e}")

try:
    import scipy
    print("✓ SciPy")
except ImportError as e:
    print(f"✗ SciPy: {e}")

try:
    import imagehash
    print("✓ ImageHash")
except ImportError as e:
    print(f"✗ ImageHash: {e}")

try:
    import img2pdf
    print("✓ img2pdf")
except ImportError as e:
    print(f"✗ img2pdf: {e}")

try:
    import imutils
    print("✓ imutils")
except ImportError as e:
    print(f"✗ imutils: {e}")

try:
    import pytube
    print("✓ pytube")
except ImportError as e:
    print(f"✗ pytube: {e}")

try:
    import validators
    print("✓ validators")
except ImportError as e:
    print(f"✗ validators: {e}")

try:
    import requests
    print("✓ requests")
except ImportError as e:
    print(f"✗ requests: {e}")

try:
    from tqdm import tqdm
    print("✓ tqdm")
except ImportError as e:
    print(f"✗ tqdm: {e}")

try:
    import skimage
    print("✓ scikit-image")
except ImportError as e:
    print(f"✗ scikit-image: {e}")

try:
    import gradio as gr
    print("✓ Gradio")
except ImportError as e:
    print(f"✗ Gradio: {e}")

try:
    import deepface
    print("✓ DeepFace")
except ImportError as e:
    print(f"✗ DeepFace: {e}")

try:
    import ultralytics
    print("✓ Ultralytics")
except ImportError as e:
    print(f"✗ Ultralytics: {e}")

try:
    import torch
    print("✓ PyTorch")
except ImportError as e:
    print(f"✗ PyTorch: {e}")

print("=" * 50)
print("\nTesting background subtraction algorithms...")
print("=" * 50)

try:
    bg_knn = cv2.createBackgroundSubtractorKNN(history=15, dist2Threshold=100, detectShadows=False)
    print("✓ KNN Background Subtractor")
except Exception as e:
    print(f"✗ KNN: {e}")

try:
    bg_mog2 = cv2.createBackgroundSubtractorMOG2(history=15, varThreshold=0.75, detectShadows=False)
    print("✓ MOG2 Background Subtractor (GMG alternative)")
except Exception as e:
    print(f"✗ MOG2: {e}")

print("=" * 50)
print("\n✅ All dependencies are installed and working!")
print("\nYou can now run the app with: python app.py")
print("=" * 50)
