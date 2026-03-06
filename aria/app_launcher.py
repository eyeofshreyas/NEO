import os
import time
import difflib
import pyautogui

class AppLauncher:
    def __init__(self, tts_manager):
        self.tts_manager = tts_manager
        self.app_paths = {}
        import threading
        threading.Thread(target=self.index_apps, daemon=True).start()

    def index_apps(self):
        """Scans Start Menu for .lnk files to build an app index."""
        print("Indexing apps...")
        paths = [
            os.path.join(os.getenv('ProgramData'), r'Microsoft\Windows\Start Menu\Programs'),
            os.path.join(os.getenv('APPDATA'), r'Microsoft\Windows\Start Menu\Programs')
        ]
        
        for path in paths:
            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith(".lnk"):
                        name = file.lower().replace(".lnk", "")
                        full_path = os.path.join(root, file)
                        self.app_paths[name] = full_path
        print(f"Indexed {len(self.app_paths)} apps.")

    def _open_via_windows_search(self, app_name: str):
        """
        Final fallback: use Windows Search bar to find and open any app.
        Works for UWP/Store apps (WhatsApp, Teams, Xbox, etc.) that are
        not in PATH and have no shell association.
        """
        print(f"Trying Windows Search for: {app_name}")
        self.tts_manager.speak(f"Searching for {app_name}...")

        # Open Start Menu / Windows Search
        pyautogui.press("win")
        time.sleep(0.8)

        # Type the app name (Win Search auto-clears previous input)
        pyautogui.hotkey("ctrl", "a")
        time.sleep(0.1)
        pyautogui.write(app_name, interval=0.05)
        time.sleep(1.5)  # Wait for results to load

        # Press Enter to open the Best Match
        pyautogui.press("enter")
        time.sleep(2.5)  # Wait for app to launch

    def open_desktop_app(self, app_name: str):
        app_name = app_name.lower()
        
        # 1. Exact Match from indexed .lnk files
        if app_name in self.app_paths:
            try:
                self.tts_manager.speak(f"Opening {app_name}")
                os.startfile(self.app_paths[app_name])
                return
            except Exception as e:
                print(f"Error opening {app_name}: {e}")

        # 2. Substring Match (e.g. "chrome" -> "google chrome")
        substring_matches = [name for name in self.app_paths if app_name in name]
        if substring_matches:
            best_match = sorted(substring_matches, key=len)[0]
            try:
                self.tts_manager.speak(f"Opening {best_match}")
                os.startfile(self.app_paths[best_match])
                return
            except Exception as e:
                print(f"Error opening {best_match}: {e}")

        # 3. Fuzzy Match (Stricter threshold)
        matches = difflib.get_close_matches(app_name, list(self.app_paths.keys()), n=1, cutoff=0.8)
        if matches:
            best_match = matches[0]
            try:
                self.tts_manager.speak(f"Opening {best_match}")
                os.startfile(self.app_paths[best_match])
                return
            except Exception as e:
                print(f"Error opening {best_match}: {e}")

        # 4. Windows Search fallback — catches everything else
        # (UWP/Store apps, apps not in Start Menu index, etc.)
        try:
            self._open_via_windows_search(app_name)
        except Exception as e:
            self.tts_manager.speak(f"I couldn't find or open {app_name}.")
            print(f"Windows Search fallback also failed for {app_name}: {e}")

