try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    import pvporcupine
except ImportError:
    pvporcupine = None

try:
    import pyaudio
except ImportError:
    pyaudio = None

try:
    from faster_whisper import WhisperModel
    _WHISPER_AVAILABLE = True
except ImportError:
    _WHISPER_AVAILABLE = False

import logging
import wave
import tempfile
import os
import struct
import threading
import time
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded Whisper model (loaded once on first use)
# ---------------------------------------------------------------------------
_whisper_model = None

def _get_whisper_model(model_size: str = "base") -> "WhisperModel | None":
    """Returns a cached WhisperModel, loading it on first call."""
    global _whisper_model
    if not _WHISPER_AVAILABLE:
        return None
    if _whisper_model is None:
        try:
            logger.info(f"Loading Whisper model '{model_size}' (first use – may take a moment)...")
            _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
            logger.info("Whisper model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            return None
    return _whisper_model


class WakeWordListener:
    def __init__(self, on_wake_word_detected, on_command_detected=None, tts_manager=None, access_key=None):
        """
        on_wake_word_detected: Callback when wake word is heard.
        on_command_detected: Callback with transcribed text.
        tts_manager: Dependency to check for active speech (Anti-Echo).
        """
        self.on_wake_word_detected = on_wake_word_detected
        self.on_command_detected = on_command_detected
        self.tts_manager = tts_manager
        self.access_key = access_key or os.getenv("PICOVOICE_ACCESS_KEY")
        self.last_speech_end_time = 0 # Timestamp when TTS last finished speaking
        
        self.porcupine = None
        self.pa = None
        self.audio_stream = None
        self.is_listening = False
        self.is_paused = False # New explicit pause flag
        
    def pause(self):
        """Temporarily pauses the listener and closes the stream."""
        self.is_paused = True
        self._close_audio_stream()
        
    def resume(self):
        """Resumes listening and re-opens the stream."""
        self.last_speech_end_time = time.time() # Reset cooldown on resume
        self.is_paused = False
        self._start_audio_stream()
        self.thread = None
        
        if not self.access_key:
             logger.error("Error: PICOVOICE_ACCESS_KEY not found.")
        
        if sr is None:
            logger.error("speech_recognition module not found.")

    def start(self):
        """Start listening for wake word in background."""
        # Hardware might not be ready, but we start the thread which will init it
        if self.is_listening:
            return

        # Explicit check before starting thread to avoid useless threads
        if not self.access_key or pvporcupine is None or pyaudio is None:
            logger.warning("Cannot start Wake Word Listener: Missing dependencies or keys.")
            return

        self.is_listening = True
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()
        logger.info("Wake Word Listener background thread started (Hardware initializing...)")

    def stop(self):
        """Stop listening."""
        self.is_listening = False
        if self.thread:
            self.thread.join(timeout=1.0)
        logger.info("Wake Word Listener stopped.")

    def _init_hardware(self):
        """Initializes microphone and Porcupine engine. returns True if success."""
        try:
            if self.porcupine is None:
                self.porcupine = pvporcupine.create(
                    access_key=self.access_key,
                    keywords=['jarvis', 'computer', 'alexa'] 
                )
                logger.info(f"Wake Word Engine Initialized. Keywords: Jarvis, Computer")
            
            if self.pa is None:
                self.pa = pyaudio.PyAudio()
                
            return True
        except Exception as e:
            # If access key is invalid or network error
            logger.error(f"Failed to initialize Wake Word hardware: {e}")
            return False

    def _listen_loop(self):
        if not self._init_hardware():
            self.is_listening = False
            return

        try:
            self._start_audio_stream()
            logger.info("Microphone Active. Listening for Wake Word...")

            while self.is_listening:
                try:
                    # Check explicit pause first - if paused, stream is likely closed, so wait
                    if self.is_paused:
                        time.sleep(0.1)
                        continue

                    if self.audio_stream is None:
                         # Re-open if closed (e.g. after command listen or resume)
                         self._start_audio_stream()

                    # ALWAYS read the frame if stream exists
                    if self.audio_stream:
                        pcm = self.audio_stream.read(self.porcupine.frame_length, exception_on_overflow=False)
                        pcm = struct.unpack_from("h" * self.porcupine.frame_length, pcm)
                    else:
                        time.sleep(0.1)
                        continue

                    # Anti-Echo: Pause listening if Aria is speaking
                    if self.tts_manager and self.tts_manager.is_speaking:
                         self.last_speech_end_time = time.time()
                         continue
                    
                    # Cooldown: Wait 1.5s after speech ends
                    if hasattr(self, 'last_speech_end_time') and (time.time() - self.last_speech_end_time < 1.5):
                        continue

                    # Process wake word
                    keyword_index = self.porcupine.process(pcm)
                    
                    if keyword_index >= 0:
                        logger.info(f"Wake Word Detected! (Index: {keyword_index})")
                        
                        # 1. Notify wake word (interrupts TTS)
                        if self.on_wake_word_detected:
                            self.on_wake_word_detected()
                        
                        # 2. Capture the actual command via speech recognition
                        if self.on_command_detected and sr:
                            self._capture_command()

                except OSError as e:
                     # Common in audio streams, safe to ignore occasionally
                     pass
                except Exception as e:
                     logger.error(f"Unexpected error in listen loop: {e}")
                     
        except Exception as e:
            logger.error(f"Error in Wake Word loop setup: {e}")
        finally:
            self._close_audio_stream()

    def _start_audio_stream(self):
        if self.audio_stream is not None: return
        self.audio_stream = self.pa.open(
            rate=self.porcupine.sample_rate,
            channels=1,
            format=pyaudio.paInt16,
            input=True,
            frames_per_buffer=self.porcupine.frame_length
        )

    def _close_audio_stream(self):
        if self.audio_stream:
            self.audio_stream.close()
            self.audio_stream = None

    def _record_audio(self, timeout: float = 5.0, phrase_limit: float = 10.0) -> bytes | None:
        """
        Records audio from the microphone using PyAudio directly.
        Returns raw PCM bytes (16-bit mono 16kHz) or None on failure.
        """
        if not self.pa:
            logger.error("PyAudio not initialized, cannot record.")
            return None

        RATE = 16000
        CHUNK = 1024
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        SILENCE_THRESHOLD = 500   # RMS below this = silence
        SILENCE_CHUNKS = int(RATE / CHUNK * 1.5)  # 1.5s of silence ends recording

        stream = self.pa.open(
            format=FORMAT, channels=CHANNELS, rate=RATE,
            input=True, frames_per_buffer=CHUNK
        )

        logger.info("Recording command (speak now)...")
        frames = []
        silent_chunks = 0
        total_chunks = 0
        max_chunks = int(RATE / CHUNK * (timeout + phrase_limit))

        # Wait up to `timeout` seconds for speech to start
        speech_started = False
        timeout_chunks = int(RATE / CHUNK * timeout)

        try:
            while total_chunks < max_chunks:
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
                total_chunks += 1

                # Compute RMS amplitude to detect speech
                import audioop
                rms = audioop.rms(data, 2)

                if not speech_started:
                    if rms > SILENCE_THRESHOLD:
                        speech_started = True
                        logger.debug("Speech detected, recording...")
                    elif total_chunks > timeout_chunks:
                        logger.info("No speech detected within timeout.")
                        break
                else:
                    if rms < SILENCE_THRESHOLD:
                        silent_chunks += 1
                        if silent_chunks >= SILENCE_CHUNKS:
                            logger.debug("End of speech detected.")
                            break
                    else:
                        silent_chunks = 0
        finally:
            stream.stop_stream()
            stream.close()

        if not speech_started or len(frames) < 2:
            return None

        return b"".join(frames)

    def _transcribe_with_whisper(self, pcm_bytes: bytes) -> str | None:
        """
        Transcribes raw 16-bit mono 16kHz PCM bytes using faster-whisper.
        Saves to a temp WAV file, runs Whisper, returns transcript string.
        """
        model = _get_whisper_model("base")
        if model is None:
            return None

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
                with wave.open(f, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)  # 16-bit
                    wf.setframerate(16000)
                    wf.writeframes(pcm_bytes)

            segments, _ = model.transcribe(tmp_path, beam_size=5, language="en")
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return text if text else None
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")
            return None
        finally:
            try:
                import os
                os.remove(tmp_path)
            except Exception:
                pass

    def _capture_command(self):
        """Pauses wake word listener and captures + transcribes a voice command.

        Priority:
          1. faster-whisper (local, offline, accurate)
          2. SpeechRecognition + Google API (fallback if Whisper missing)
        """
        logger.info("Listening for command...")

        # Close Porcupine stream to free mic
        self._close_audio_stream()

        text = None

        # --- Path 1: faster-whisper (preferred) ---
        if _WHISPER_AVAILABLE and self.pa:
            pcm = self._record_audio(timeout=5.0, phrase_limit=10.0)
            if pcm:
                logger.info("Transcribing with faster-whisper (local)...")
                text = self._transcribe_with_whisper(pcm)
                if text:
                    logger.info(f"Whisper heard: '{text}'")
                else:
                    logger.info("Whisper: could not understand audio.")
            else:
                logger.info("No speech captured (timeout).")

        # --- Path 2: SpeechRecognition fallback ---
        elif sr:
            logger.info("faster-whisper not available, falling back to Google STT...")
            r = sr.Recognizer()
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                try:
                    audio = r.listen(source, timeout=5.0, phrase_time_limit=10.0)
                    text = r.recognize_google(audio)
                    logger.info(f"Google STT heard: '{text}'")
                except sr.WaitTimeoutError:
                    logger.info("No command heard (timeout).")
                except sr.UnknownValueError:
                    logger.info("Could not understand audio.")
                except Exception as e:
                    logger.error(f"Google STT error: {e}")
        else:
            logger.error("No STT engine available (install faster-whisper or SpeechRecognition).")

        if self.on_command_detected:
            self.on_command_detected(text)  # None = no speech / failure

        # Re-opening Porcupine stream happens in main loop
        logger.info("Resuming Wake Word listener...")
