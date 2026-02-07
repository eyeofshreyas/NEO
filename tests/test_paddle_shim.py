import sys
import traceback

# Shim code
try:
    import langchain
    import langchain_community.docstore
    sys.modules["langchain.docstore"] = langchain_community.docstore
    
    import langchain_text_splitters
    sys.modules["langchain.text_splitter"] = langchain_text_splitters
    
    print("[Shim] Applied langchain.docstore and text_splitter shims.")
except Exception as e:
    print(f"[Shim] Failed: {e}")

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
