
import json
import logging
import os
from typing import Dict, Any, List
import ollama
from aria.executor.state_monitor import DesktopStateMonitor

logger = logging.getLogger(__name__)

class PlannerBrain:
    """
    Planner Brain responsible for decomposing natural language requests into
    executable desktop automation plans using Llama 3.2.
    """
    
    # Valid keys allowed in the prompt
    ALLOWED_KEYS = ["open_app", "close_app", "type", "press", "wait", "click", "read_screen", "analyze_screen", "browser_open", "browser_click", "browser_type", "browser_analyze"]

    def __init__(self, model_name: str = "llama3.2"):
        self.model_name = model_name
        self.last_request = None # Track for learning
        self.system_prompt = self._load_system_prompt()
        
        from .learning_manager import LearningManager
        self.learning_manager = LearningManager()
        try:
            self.state_monitor = DesktopStateMonitor()
        except:
            self.state_monitor = None

    def _load_system_prompt(self) -> str:
        """Loads the system prompt from the file."""
        prompt_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "aria_system_prompt_v2.md")
        # Fallback to absolute path just in case
        if not os.path.exists(prompt_path):
             prompt_path = r"d:\CODEING\PROJECTS\ARIA\aria_system_prompt_v2.md"
             
        try:
            if os.path.exists(prompt_path):
                with open(prompt_path, "r", encoding="utf-8") as f:
                    logger.info(f"Loaded system prompt from {prompt_path}")
                    return f.read()
            else:
                logger.warning(f"System prompt file not found at {prompt_path}, using default.")
        except Exception as e:
            logger.error(f"Error reading system prompt file: {e}")
            
        return """You are Aria's Planner Brain. Output JSON actions.""" # Fallback minimal prompt

    async def generate_plan(self, user_request: str) -> Dict[str, Any]:
        """
        Generates a JSON action plan from a user request.
        """
        logger.info(f"Generating plan for request: {user_request}")
        self.last_request = user_request
        
        # 1. OPTIMIZATION: Check Memory (Learning Manager)
        if self.learning_manager:
            proven_plan = self.learning_manager.get_proven_plan(user_request)
            if proven_plan:
                logger.info("⚡ Using proven plan from Memory!")
                return proven_plan
        
        # Get Context
        active_window = "Unknown"
        if self.state_monitor:
            active_window = self.state_monitor.get_active_window_title()
            
        context_prompt = f"Current Active Window: {active_window}"
        logger.info(f"Planner Context: {context_prompt}")
        
        # Inject context at the very end of the system prompt for maximum attention
        full_system_prompt = f"""{self.system_prompt}

**Browser Instructions:**
- Use `browser_open` for ANY website request (e.g. "Google something", "Open YouTube").
- Use `browser_analyze` if values are visual or hard to scrape.


**CURRENT CONTEXT:**
{context_prompt}

**NOTE:**
If the app is already the Active Window, you can skip 'open_app', but IF IN DOUBT, generating 'open_app' is safer to ensure focus."""
        
        try:
            response = ollama.chat(model=self.model_name, messages=[
                {'role': 'system', 'content': full_system_prompt},
                {'role': 'user', 'content': user_request},
            ])
            
            content = response['message']['content']
            logger.debug(f"Raw model response: {content}")
            
            # Clean up potential markdown formatting
            content = content.replace("```json", "").replace("```", "").strip()
            
            plan = json.loads(content)
            
            # Basic validation
            if "actions" not in plan:
                logger.warning("Model output missing 'actions' key")
                return {"actions": []}
                
            return plan
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from model: {e}")
            return {"actions": [], "error": "Invalid JSON response"}
        except Exception as e:
            logger.error(f"Error calling Planner Brain: {e}")
            return {"actions": [], "error": str(e)}
