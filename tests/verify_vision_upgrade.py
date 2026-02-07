import logging
import sys
import os
import time

logging.basicConfig(level=logging.INFO)

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from aria.vision.vision_manager import VisionManager
from aria.brain import AriaBrain

def test_ocr():
    print("[-] Initializing VisionManager...")
    vm = VisionManager()
    
    if hasattr(vm, 'use_paddle') and vm.use_paddle:
        print("[+] PaddleOCR is ENABLED (Unexpected for Phase 2).")
    else:
        print("[+] Using Tesseract (Phase 2 Standard).")
        
    print("[-] Testing OCR (Find 'File')...")
    coords = vm.find_text("File")
    if coords:
        print(f"[+] Found 'File' at {coords}")
    else:
        print("[-] 'File' not found on screen.")

def test_vision_llm():
    print("\n[-] Testing Local Vision Model (Qwen 2.5 VL)...")
    brain = AriaBrain()
    vm = VisionManager()
    
    print("[-] Capturing screen...")
    img_b64 = vm.capture_screen_base64()
    
    print("[-] Asking AI to describe screen...")
    # Use "local-vision" to trigger the config lookup
    response = brain.ask_vision("Describe what you see on this screen in one sentence.", img_b64, model_name="local-vision")
    
    print(f"\n[AI Response]: {response}")

if __name__ == "__main__":
    print("=== ARIA PHASE 2 VERIFICATION ===")
    try:
        test_ocr()
        test_vision_llm()
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
    input("\nPress Enter to exit...")
