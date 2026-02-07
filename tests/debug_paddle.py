import sys
import traceback

print(f"Python: {sys.executable}")
try:
    print("Attempting to import PaddleOCR...")
    from paddleocr import PaddleOCR
    print("Success!")
except ImportError:
    print("Import Failed!")
    traceback.print_exc()
except Exception:
    print("An error occurred!")
    traceback.print_exc()
