
import subprocess
import time
import pyautogui
import keyboard
import logging
import shutil
from aria.executor.error_types import AppNotFoundError

logger = logging.getLogger(__name__)


class WindowsAdapter:
    """
    Windows-specific automation adapter.
    Wraps pyautogui, keyboard, and subprocess for GUI control.
    """

    # ── App management ────────────────────────────────────────────────────────

    def open_app(self, name: str) -> bool:
        """
        Open an application by name using a 4-step fallback chain:
          1. PATH / shutil.which  — standard executables
          2. shell 'start <name>' — registered shell verbs and protocols
          3. shell start protocol — UWP protocol (e.g. whatsapp:)
          4. Windows Search bar  — any app installed on the system (final fallback)
        """
        logger.info("Opening app: %s", name)
        clean_name = name.lower().strip()

        # ── 1. Try PATH / executable ──────────────────────────────────────────
        executable_path = shutil.which(clean_name) or shutil.which(clean_name + ".exe")
        if executable_path:
            try:
                subprocess.Popen(executable_path, shell=True)
                time.sleep(2.0)
                logger.info("Opened via PATH: %s", executable_path)
                return True
            except Exception:
                pass

        # ── 2. Try standard shell start (notepad, calc, etc.) ─────────────────
        try:
            subprocess.run(f"start {clean_name}", shell=True, check=True, timeout=5)
            time.sleep(2.0)
            logger.info("Opened via shell start: %s", clean_name)
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass

        # ── 3. Try UWP protocol (e.g. whatsapp:, ms-settings:) ───────────────
        try:
            subprocess.run(f"start {clean_name}:", shell=True, check=True, timeout=5)
            time.sleep(2.0)
            logger.info("Opened via UWP protocol: %s:", clean_name)
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass

        # ── 4. Windows Search fallback (catches ALL installed apps) ──────────
        # This searches the Windows Start Menu, including Store/UWP apps
        # that are not registered in PATH or via shell protocols.
        logger.info("Falling back to Windows Search for: %s", name)
        try:
            return self._open_via_windows_search(name)
        except Exception as e:
            logger.error("Windows Search fallback failed for %s: %s", name, e)
            raise AppNotFoundError(f"Could not open application: {name}")

    def _open_via_windows_search(self, name: str) -> bool:
        """
        Open an app by searching for it in the Windows Start Menu search bar.

        Steps:
          1. Press Windows key to open Start / Search
          2. Type the app name (clears any previous search automatically)
          3. Wait for search results to load
          4. Press Enter to open the top result
          5. Wait for the app to launch
        """
        logger.info("Opening via Windows Search: %s", name)

        # Open Start Menu / Windows Search
        pyautogui.press("win")
        time.sleep(0.8)  # Wait for Start menu animation

        # Clear any existing search text and type the app name
        pyautogui.hotkey("ctrl", "a")
        time.sleep(0.1)
        pyautogui.write(name, interval=0.05)  # Slow enough to avoid key-drop
        time.sleep(1.5)  # Wait for search results to populate

        # Press Enter to open the top result (Best Match)
        pyautogui.press("enter")
        time.sleep(2.5)  # Wait for app to launch

        logger.info("Launched '%s' via Windows Search", name)
        return True



    def close_app(self, name: str) -> bool:
        logger.info("Closing app: %s", name)
        try:
            subprocess.run(f"taskkill /IM {name}.exe /F", shell=True, check=True)
            return True
        except subprocess.CalledProcessError:
            logger.warning("Could not close %s — not running?", name)
            return False

    # ── Mouse actions ─────────────────────────────────────────────────────────

    def click(self, x: int, y: int) -> bool:
        """Single left-click at pixel (x, y)."""
        logger.info("Click at (%d, %d)", x, y)
        pyautogui.click(x=x, y=y)
        return True

    def double_click(self, x: int, y: int) -> bool:
        """Double left-click at pixel (x, y)."""
        logger.info("Double-click at (%d, %d)", x, y)
        pyautogui.doubleClick(x=x, y=y)
        return True

    def right_click(self, x: int, y: int) -> bool:
        """Right-click at pixel (x, y)."""
        logger.info("Right-click at (%d, %d)", x, y)
        pyautogui.rightClick(x=x, y=y)
        return True

    def scroll(self, direction: str = "down", amount: int = 3) -> bool:
        """Scroll the mouse wheel. direction='up'|'down', amount=number of clicks."""
        clicks = amount if direction == "up" else -amount
        logger.info("Scroll %s (%d clicks)", direction, amount)
        pyautogui.scroll(clicks)
        return True

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.5) -> bool:
        """Click and drag from (x1,y1) to (x2,y2)."""
        logger.info("Drag (%d,%d) → (%d,%d)", x1, y1, x2, y2)
        pyautogui.moveTo(x1, y1)
        pyautogui.dragTo(x2, y2, duration=duration, button="left")
        return True

    def move_to(self, x: int, y: int) -> bool:
        """Move mouse to (x, y) without clicking."""
        pyautogui.moveTo(x, y)
        return True

    # ── Keyboard actions ──────────────────────────────────────────────────────

    def type_text(self, text: str) -> bool:
        """Type text using pyautogui (supports unicode via clipboard paste for speed)."""
        logger.info("Typing text: %s", text[:50] + ("..." if len(text) > 50 else ""))
        # Use pyperclip + paste for non-ASCII or long text — more reliable
        try:
            import pyperclip
            pyperclip.copy(text)
            pyautogui.hotkey("ctrl", "v")
        except Exception:
            pyautogui.write(text, interval=0.02)
        return True

    def press_key(self, key: str) -> bool:
        """
        Press a key or keyboard shortcut.
        Supports: 'enter', 'tab', 'escape', 'ctrl+c', 'ctrl+v', 'win', 'alt+f4', etc.
        """
        logger.info("Press key: %s", key)
        if "+" in key:
            # Hotkey: e.g. 'ctrl+c', 'ctrl+shift+t'
            parts = [p.strip() for p in key.split("+")]
            pyautogui.hotkey(*parts)
        else:
            pyautogui.press(key)
        return True

    def wait(self, seconds: float) -> bool:
        logger.info("Waiting %.1fs", seconds)
        time.sleep(float(seconds))
        return True

    # ── Screen reading ────────────────────────────────────────────────────────

    def read_screen(self) -> str:
        """
        Capture the screen and extract all visible text via Tesseract OCR.
        Returns plain text string.
        """
        logger.info("Reading screen via OCR")
        try:
            import pytesseract
            import pyautogui
            screenshot = pyautogui.screenshot()
            text = pytesseract.image_to_string(screenshot)
            logger.info("OCR complete: %d chars", len(text))
            return text.strip()
        except Exception as e:
            logger.warning("Screen OCR failed: %s", e)
            return f"OCR unavailable: {e}"
