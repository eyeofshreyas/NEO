from fastapi import APIRouter, HTTPException, Depends
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.dependencies import get_system_monitor, get_aria_core
from aria.system_monitor import SystemMonitor
from aria.aria_core import AriaCore
from aria.logger import setup_logger
import traceback

logger = setup_logger(__name__)

router = APIRouter()

@router.get("/system/health")
def get_system_health(monitor: SystemMonitor = Depends(get_system_monitor)):
    try:
        battery = monitor.get_battery_status()
        cpu = monitor.get_cpu_usage()
        return {
            "battery": battery,
            "cpu": cpu,
            "status": "healthy" # Simplified
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@router.get("/features")
def get_features_status(aria: AriaCore = Depends(get_aria_core)):
    return {
        "calendar": aria.calendar.service is not None,
        "gmail": aria.email.service is not None,
        "notion": aria.notion.client is not None,
        "memory": True, # Assuming memory is always on if initialized
        "voice": True
    }

@router.post("/system/vision/analyze")
def analyze_screen(save_debug: bool = False, aria: AriaCore = Depends(get_aria_core)):
    """Trigger screen analysis using VisionManager (OCR + screenshot)."""
    try:
        # Try via DesktopExecutor's vision manager first
        vision = None
        if hasattr(aria, 'executor') and hasattr(aria.executor, 'vision_manager'):
            vision = aria.executor.vision_manager
        elif hasattr(aria, 'vision_manager'):
            vision = aria.vision_manager
        
        if vision is None:
            # Fallback: instantiate VisionManager directly
            from aria.vision.vision_manager import VisionManager
            vision = VisionManager()
        
        # Capture screen as base64
        screenshot_b64 = vision.capture_screen_base64()
        
        # Extract text via OCR
        try:
            screen_img = vision.capture_screen()
            import pytesseract
            ocr_text = pytesseract.image_to_string(screen_img)
        except Exception as ocr_err:
            ocr_text = f"OCR unavailable: {ocr_err}"
        
        return {
            "status": "success",
            "screenshot_base64": screenshot_b64[:200] + "...",  # truncate for response
            "ocr_text_preview": ocr_text[:500].strip(),
            "message": "Screen analysis complete"
        }
    except Exception as e:
        logger.error(f"Error in analyze_screen: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

