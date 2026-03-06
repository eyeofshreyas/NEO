import warnings
import threading
import logging
# Suppress pkg_resources deprecation warning from pygame and others
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

from .brain import AriaBrain
from .agent.factory import build_agent_loop
from .calendar_manager import CalendarManager
from .notion_manager import NotionManager
from .file_automation import FileAutomator
from .system_control import SystemControl
from .command_intent_classifier import CommandIntentClassifier
from .file_manager import FileManager
from .weather_manager import WeatherManager
from .clipboard_screenshot import ClipboardScreenshot
from .system_monitor import SystemMonitor
from .email_manager import EmailManager
from .proactive_manager import ProactiveManager
from .memory_manager import MemoryManager
from .music_library import MusicManager
from .wake_word_listener import WakeWordListener
from .water_manager import WaterManager

# New Modules
from .tts_manager import TTSManager
from .app_launcher import AppLauncher
from .speech_input import SpeechInput
from .greeting_service import GreetingService
from .command_processor import CommandProcessor
from .logger import setup_logger

logger = setup_logger(__name__)

class AriaCore:
    def __init__(self, on_speak=None, notification_manager=None, connection_manager=None):
        """
        on_speak: Callback function(text) to update GUI or logs when Aria speaks.
        """
        # Initialize Core Components
        self.brain = AriaBrain()
        self.calendar = CalendarManager()
        self.notion = NotionManager()
        self.automator = FileAutomator()
        self.system_control = SystemControl()
        self.command_classifier = CommandIntentClassifier(self.brain)
        self.file_manager = FileManager()
        self.weather_manager = WeatherManager()
        self.clipboard_screenshot = ClipboardScreenshot()
        self.system_monitor = SystemMonitor()
        self.email_manager = EmailManager()
        self.music_manager = MusicManager()
        self.memory_manager = MemoryManager() # Initialize Long-Term Memory
        
        # Alias for backward compatibility
        self.email = self.email_manager

        # Initialize New Modules
        self.tts_manager = TTSManager(on_speak=on_speak)
        self.app_launcher = AppLauncher(self.tts_manager)
        self.speech_input = SpeechInput(self.tts_manager)
        self.water_manager = WaterManager(
            tts_manager=self.tts_manager, 
            notification_manager=notification_manager,
            weather_manager=self.weather_manager,
            system_control=self.system_control
        )
        
        self.greeting_service = GreetingService(
            calendar_manager=self.calendar,
            weather_manager=self.weather_manager,
            email_manager=self.email_manager,
            brain=self.brain
        )
        self.proactive_manager = ProactiveManager(
            calendar_manager=self.calendar, 
            system_control=self.system_control, 
            tts_manager=self.tts_manager, 
            app_launcher=self.app_launcher,
            brain=self.brain,
            weather_manager=self.weather_manager,
            notification_manager=notification_manager
        )
        self.notification_manager = notification_manager
        self.proactive_manager.start_monitoring()

        # ── Autonomous Agent Loop (PicoClaw-style) ──────────────────────────
        try:
            self.agent_loop = build_agent_loop(
                brain=self.brain,
                enable_heartbeat=True,
                on_tool_start=self._on_agent_tool_start,
                on_tool_end=self._on_agent_tool_end,
            )
            logger.info("✅ AgentLoop initialized with autonomous tool use")
        except Exception as _agent_err:
            logger.warning("⚠️  AgentLoop could not be initialized: %s", _agent_err)
            self.agent_loop = None
        # ────────────────────────────────────────────────────────────────────

        self.command_processor = CommandProcessor(
            tts_manager=self.tts_manager,
            app_launcher=self.app_launcher,
            brain=self.brain,
            calendar=self.calendar,
            notion=self.notion,
            automator=self.automator,
            system_control=self.system_control,
            command_classifier=self.command_classifier,
            file_manager=self.file_manager,
            weather_manager=self.weather_manager,
            clipboard_screenshot=self.clipboard_screenshot,
            system_monitor=self.system_monitor,
            email_manager=self.email_manager,
            greeting_service=self.greeting_service,
            music_manager=self.music_manager,
            memory_manager=self.memory_manager, # Pass Memory Manager
            water_manager=self.water_manager,
            connection_manager=connection_manager
        )

        # Initialize Wake Word Listener
        self.wake_word_listener = WakeWordListener(
            on_wake_word_detected=self._on_wake_word,
            on_command_detected=self._on_voice_command,
            tts_manager=self.tts_manager
        )
        self.wake_word_listener.start()
        
        # Inject listener into processor for pause/resume control
        self.command_processor.set_wake_word_listener(self.wake_word_listener)

        self.check_microphones()
        


    def _on_wake_word(self):
        """Callback when wake word is detected."""
        logger.info("🔴 Wake Word Detected! Interrupting...")
        
        # 1. Interrupt TTS and Command Processing
        self.command_processor.stop_current_processing()
        
        # 2. Play listening sound (optional)
        # We rely on WakeWordListener to switch to listening mode now.

    def _on_voice_command(self, text: str):
        """Callback when voice command is captured."""
        if not text:
            return

        logger.info(f"🎤 Voice Command Received: {text}")
        
        # Process the command directly
        # Use classify first for logging/debugging context if needed, 
        # but process_command does it too.
        self.process_command(text)

    # --- Properties for Backward Compatibility ---

    @property
    def on_speak(self):
        return self.tts_manager.on_speak

    @on_speak.setter
    def on_speak(self, callback):
        self.tts_manager.on_speak = callback

    @property
    def tts_enabled(self):
        return self.tts_manager.tts_enabled

    @property
    def wake_word(self):
        return self.command_processor.wake_word

    @wake_word.setter
    def wake_word(self, value):
        self.command_processor.wake_word = value

    @property
    def last_ui_action(self):
        return self.command_processor.last_ui_action

    @last_ui_action.setter
    def last_ui_action(self, value):
        self.command_processor.last_ui_action = value
        
    @property
    def pending_email(self):
        return self.command_processor.pending_email
        
    @pending_email.setter
    def pending_email(self, value):
        self.command_processor.pending_email = value

    # --- Delegated Methods ---

    def set_tts_enabled(self, enabled: bool):
        self.tts_manager.set_tts_enabled(enabled)

    def speak(self, text, print_text=True):
        self.tts_manager.speak(text, print_text)

    def listen(self):
        return self.speech_input.listen()

    def check_microphones(self):
        self.speech_input.check_microphones()

    def get_time_based_greeting(self):
        return self.greeting_service.get_time_based_greeting()

    def get_morning_briefing(self):
        return self.greeting_service.get_morning_briefing()

    def process_command(self, text: str, model_name: str = "openai", intent_data: dict = None, extra_data: dict = None):
        # Always interrupt previous command when a new one comes in
        self.command_processor.stop_current_processing()
        
        self.command_processor.process_command(text, model_name, intent_data, extra_data)

    def safe_open_url(self, url: str, description: str = ""):
        return self.command_processor.safe_open_url(url, description)

    def index_apps(self):
        # Already handled by AppLauncher in background thread
        pass 

    def open_desktop_app(self, app_name: str):
        self.app_launcher.open_desktop_app(app_name)

    # ── Agent loop public API ────────────────────────────────────────────────

    def agent_ask(
        self,
        user_message: str,
        session_key: str = "default",
        extra_instructions: str = "",
    ) -> str:
        """Send a message through the autonomous agent loop (with tool use).

        Falls back to brain.ask() if the agent loop is not available.
        """
        if self.agent_loop is not None:
            try:
                return self.agent_loop.run(
                    user_message,
                    session_key=session_key,
                    extra_instructions=extra_instructions,
                )
            except Exception as exc:
                logger.error("AgentLoop.run failed: %s", exc)
        # Fallback to plain brain
        return self.brain.ask(user_message)

    def agent_stream(
        self,
        user_message: str,
        session_key: str = "default",
    ):
        """Stream the agent's response token by token."""
        if self.agent_loop is not None:
            try:
                yield from self.agent_loop.run_stream(user_message, session_key=session_key)
                return
            except Exception as exc:
                logger.error("AgentLoop.run_stream failed: %s", exc)
        # Fallback: yield from brain.stream_ask
        yield from self.brain.stream_ask(user_message)

    def _on_agent_tool_start(self, tool_name: str, args: dict) -> None:
        logger.info("🔧 Tool start: %s | args=%s", tool_name, str(args)[:120])

    def _on_agent_tool_end(self, tool_name: str, result) -> None:
        status = "❌" if result.is_error else "✅"
        logger.info("%s Tool end: %s | %s", status, tool_name, result.for_llm[:80])
