import warnings
# Suppress pkg_resources deprecation warning from pygame and others
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")
from gtts import gTTS
import os
import time
import wave
import threading
import queue
import re
import asyncio
import edge_tts
from .logger import setup_logger

logger = setup_logger(__name__)

try:
    import sounddevice as sd
    import soundfile as sf
    _SD_AVAILABLE = True
except ImportError:
    _SD_AVAILABLE = False

# Fallback: pygame (only used if sounddevice is not available)
if not _SD_AVAILABLE:
    try:
        import pygame
        _PYGAME_AVAILABLE = True
    except ImportError:
        _PYGAME_AVAILABLE = False
else:
    _PYGAME_AVAILABLE = False

# ---------------------------------------------------------------------------
# Kokoro ONNX — offline TTS (lazy-loaded on first use)
# ---------------------------------------------------------------------------
try:
    from kokoro_onnx import Kokoro
    _KOKORO_AVAILABLE = True
except ImportError:
    _KOKORO_AVAILABLE = False

_kokoro_model = None

def _get_kokoro() -> "Kokoro | None":
    """Returns a cached Kokoro model, loading it on first call."""
    global _kokoro_model
    if not _KOKORO_AVAILABLE:
        return None
    if _kokoro_model is None:
        try:
            logger_mod = setup_logger("kokoro_loader")
            logger_mod.info("Loading Kokoro ONNX model (first use – ~500MB download once)...")
            _kokoro_model = Kokoro("kokoro-v1.0.onnx", "voices.bin")
            logger_mod.info("Kokoro ONNX model loaded successfully.")
        except Exception as e:
            setup_logger("kokoro_loader").error(f"Failed to load Kokoro model: {e}")
            return None
    return _kokoro_model


class TTSManager:
    def __init__(self, on_speak=None):
        """
        on_speak: Callback function(text) to update GUI or logs when Aria speaks.
        """
        self.on_speak = on_speak
        self.tts_enabled = True
        self.tts_queue = queue.Queue()
        self.active_tasks = 0 # Track active processing (generation + playback)
        self._lock = threading.Lock()
        
        # Start TTS worker thread
        self.interrupted_flag = False
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

    def set_tts_enabled(self, enabled: bool):
        """Enable or disable TTS output."""
        self.tts_enabled = enabled
        if not enabled:
            self.stop()

    def stop(self):
        """Stop current playback and clear queue (Interrupt)."""
        # 1. Clear Queue
        with self.tts_queue.mutex:
            self.tts_queue.queue.clear()

        self.interrupted_flag = True

        # 2. Stop audio playback
        if _SD_AVAILABLE:
            try:
                sd.stop()
            except Exception:
                pass
        elif _PYGAME_AVAILABLE and pygame.mixer.get_init():
            pygame.mixer.music.stop()
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass

        logger.info("TTS Interrupted.")

    def _tts_worker(self):
        """Worker thread — synthesis priority:
          1. Kokoro ONNX  (local, offline, high quality)
          2. Edge-TTS     (Microsoft cloud, best quality)
          3. gTTS         (Google cloud, fallback)
        """
        # Create a new event loop for this thread since edge-tts is async
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        logger.info("TTS Worker started")

        while True:
            if self.tts_queue.empty():
                time.sleep(0.1)

            try:
                text = self.tts_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if text is None:
                break

            if getattr(self, "interrupted_flag", False):
                self.interrupted_flag = False
                self.tts_queue.task_done()
                continue


            # Create temp_voice folder if it doesn't exist
            voice_folder = "temp_voice"
            os.makedirs(voice_folder, exist_ok=True)

            base_name = f"her_voice_{int(time.time())}_{id(text)}"
            filename = None   # set below by whichever engine succeeds
            synthesis_ok = False

            # ------------------------------------------------------------------
            # Path 1: Kokoro ONNX — offline, no internet required
            # ------------------------------------------------------------------
            if not synthesis_ok and _KOKORO_AVAILABLE:
                kokoro = _get_kokoro()
                if kokoro:
                    try:
                        wav_path = os.path.join(voice_folder, base_name + ".wav")
                        samples, sample_rate = kokoro.create(
                            text,
                            voice="af_heart",   # warm female voice; change to any Kokoro voice
                            speed=1.0,
                            lang="en-us",
                        )
                        # Save as WAV
                        import numpy as np
                        with wave.open(wav_path, "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)  # 16-bit
                            wf.setframerate(sample_rate)
                            wf.writeframes((samples * 32767).astype(np.int16).tobytes())
                        filename = wav_path
                        synthesis_ok = True
                        logger.debug("Kokoro ONNX synthesis OK")
                    except Exception as e:
                        logger.warning(f"Kokoro synthesis failed: {e}")

            # ------------------------------------------------------------------
            # Path 2: Edge-TTS — Microsoft cloud (best quality, needs internet)
            # ------------------------------------------------------------------
            if not synthesis_ok:
                mp3_path = os.path.join(voice_folder, base_name + ".mp3")
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
                        loop.run_until_complete(
                            asyncio.wait_for(communicate.save(mp3_path), timeout=10.0)
                        )
                        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
                            filename = mp3_path
                            synthesis_ok = True
                            break
                        else:
                            logger.warning(f"Edge-TTS attempt {attempt+1}: file empty/missing")
                    except asyncio.TimeoutError:
                        logger.warning(f"Edge-TTS attempt {attempt+1} timed out")
                    except Exception as e:
                        logger.warning(f"Edge-TTS attempt {attempt+1} error: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(0.5)

            # ------------------------------------------------------------------
            # Path 3: gTTS — Google cloud (last resort)
            # ------------------------------------------------------------------
            if not synthesis_ok:
                try:
                    mp3_path = os.path.join(voice_folder, base_name + ".mp3")
                    logger.info("TTS: falling back to gTTS...")
                    tts = gTTS(text=text, lang="en", slow=False)
                    tts.save(mp3_path)
                    filename = mp3_path
                    synthesis_ok = True
                except Exception as e2:
                    logger.error(f"gTTS error: {e2}")

            if not synthesis_ok or not filename:
                logger.error("TTS: all synthesis engines failed for this utterance.")
                self.tts_queue.task_done()
                with self._lock:
                    if self.active_tasks > 0:
                        self.active_tasks -= 1
                continue

            try:
                # Play the audio file
                if os.path.exists(filename):

                    # CHECK INTERRUPTION BEFORE PLAYING
                    if getattr(self, "interrupted_flag", False):
                        logger.info("TTS Worker: Interrupted before playback.")
                        self.interrupted_flag = False
                        self.tts_queue.task_done()
                        continue

                    if _SD_AVAILABLE:
                        # --- sounddevice playback (preferred: lightweight, no file locks) ---
                        try:
                            data, samplerate = sf.read(filename, dtype="float32")
                            sd.play(data, samplerate)
                            # Poll so we can respect the interrupted_flag
                            while sd.get_stream().active:
                                if getattr(self, "interrupted_flag", False):
                                    sd.stop()
                                    break
                                time.sleep(0.05)
                        except Exception as e:
                            logger.error(f"sounddevice playback error: {e}")

                    elif _PYGAME_AVAILABLE:
                        # --- pygame fallback ---
                        if not pygame.mixer.get_init():
                            try:
                                pygame.mixer.init()
                            except Exception as e:
                                logger.error(f"pygame mixer init failed: {e}")
                                self.tts_queue.task_done()
                                continue

                        pygame.mixer.music.load(filename)
                        pygame.mixer.music.play()
                        while pygame.mixer.music.get_busy():
                            if getattr(self, "interrupted_flag", False):
                                pygame.mixer.music.stop()
                                break
                            time.sleep(0.1)
                        try:
                            pygame.mixer.music.unload()
                        except Exception:
                            pass

                    else:
                        logger.error("TTS: No audio playback library available (install sounddevice or pygame).")

                    # Cleanup temp file
                    try:
                        time.sleep(0.05)
                        os.remove(filename)
                    except Exception as e:
                        logger.warning(f"TTS Worker: Failed to delete {filename}: {e}")

                else:
                    logger.error(f"TTS Worker ERROR: Audio file {filename} does not exist!")
            except Exception as e:
                logger.error(f"Audio playback error: {e}")
            finally:
                self.tts_queue.task_done()
                with self._lock:
                    if self.active_tasks > 0:
                        self.active_tasks -= 1

    def _clean_text_for_audio(self, text):
        """Removes Markdown formatting for smoother TTS playback."""
        # Remove bold/italic markers (* or _)
        text = re.sub(r'[\*_]{1,3}', '', text)
        
        # Remove headers (#)
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
        
        # Remove code backticks
        text = re.sub(r'`', '', text)
        
        # Remove links [text](url) -> text
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        
        # Remove list bullets (optional, but helps flow)
        text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)
        
        return text.strip()

    def speak(self, text, print_text=True):
        if print_text:
            if self.on_speak:
                self.on_speak(text)
            
            try:
                logger.info(f"Aria said: {text}")
            except UnicodeEncodeError:
                logger.info(f"Aria said: {text.encode('ascii', 'replace').decode()}")
        
        # Clean text for audio
        clean_text = self._clean_text_for_audio(text)
        
        # Add to queue for background playback only if TTS is enabled
        if self.tts_enabled and clean_text:
            with self._lock:
                self.active_tasks += 1
            self.tts_queue.put(clean_text)
        else:
            # print(f"TTS: Not adding to queue. Enabled: {self.tts_enabled}, Text: {bool(clean_text)}")
            pass

    @property
    def is_speaking(self):
        """Check if TTS is currently generating or playing audio."""
        with self._lock:
            return self.active_tasks > 0

    def wait_until_done(self):
        """Blocks until speaking is completely finished."""
        while self.is_speaking:
            time.sleep(0.1)
