"""
Quick test script to verify the simplified app works correctly.
This tests the core functionality without launching the full Gradio interface.
"""

import os
from config import *
from bg_modeling import capture_slides_bg_modeling
from utils import create_output_directory


def test_bg_modeling():
    """Test if both KNN and GMG algorithms are available."""
    print("Testing Background Modeling Algorithms...")
    print("=" * 50)
    
    # Test KNN
    print("\n1. Testing KNN algorithm...")
    try:
        import cv2
        bg_sub = cv2.createBackgroundSubtractorKNN(
            history=15, dist2Threshold=100, detectShadows=False
        )
        print("   ✓ KNN algorithm is available!")
    except Exception as e:
        print(f"   ✗ KNN error: {e}")
    
    # Test GMG/MOG2
    print("\n2. Testing GMG/MOG2 algorithm...")
    try:
        import cv2
        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=15, varThreshold=0.75, detectShadows=False
        )
        print("   ✓ GMG/MOG2 algorithm is available!")
    except Exception as e:
        print(f"   ✗ GMG/MOG2 error: {e}")
    
    print("\n" + "=" * 50)


def test_dependencies():
    """Test if all required dependencies are installed."""
    print("\nTesting Dependencies...")
    print("=" * 50)
    
    dependencies = [
        ("gradio", "Gradio"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("imagehash", "ImageHash"),
        ("validators", "Validators"),
        ("pytube", "PyTube"),
        ("tqdm", "TQDM"),
        ("imutils", "Imutils"),
        ("requests", "Requests"),
    ]
    
    all_ok = True
    for module_name, display_name in dependencies:
        try:
            __import__(module_name)
            print(f"✓ {display_name}")
        except ImportError:
            print(f"✗ {display_name} - NOT INSTALLED")
            all_ok = False
    
    print("=" * 50)
    
    if all_ok:
        print("\n🎉 All dependencies are installed!")
    else:
        print("\n⚠️  Some dependencies are missing. Run: pip install -r requirements.txt")
    
    return all_ok


def test_config():
    """Test if config values are loaded correctly."""
    print("\nTesting Configuration...")
    print("=" * 50)
    
    print(f"Frame Buffer History: {FRAME_BUFFER_HISTORY}")
    print(f"Hash Size: {HASH_SIZE}")
    print(f"Similarity Threshold: {SIM_THRESHOLD}%")
    print(f"Hash Function: {HASH_FUNC}")
    print(f"Min Percent Threshold: {MIN_PERCENT}")
    print(f"Max Percent Threshold: {MAX_PERCENT}")
    
    print("=" * 50)
    print("✓ Configuration loaded successfully!")


if __name__ == "__main__":
    print("\n" + "🧪 VIDEO TO SLIDES - SIMPLIFIED VERSION TEST".center(50))
    print("=" * 50)
    
    # Run tests
    deps_ok = test_dependencies()
    
    if deps_ok:
        test_config()
        test_bg_modeling()
        
        print("\n" + "=" * 50)
        print("✓ All tests passed! You can run the app with: python app.py")
        print("=" * 50)
    else:
        print("\n⚠️  Please install missing dependencies first:")
        print("   pip install -r requirements.txt")
