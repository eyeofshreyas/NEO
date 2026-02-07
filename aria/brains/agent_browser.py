
import asyncio
import logging
import inspect
from typing import Optional, List, Dict, Any

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    from browser_use import Agent, Browser
    # browser_use has its own LLM wrappers now
    from browser_use.llm import ChatOpenAI, ChatOllama
except ImportError as e:
    # Print the specific error for debugging
    print(f"DEBUG: Import Error: {e}")
    # Fallback for dev/testing if not installed yet
    Agent = None
    ChatOllama = None
    ChatOpenAI = None

logger = logging.getLogger(__name__)

class AgentBrowser:
    """
    Wrapper around the 'browser-use' library to enable autonomous agentic browsing
    powered by local VLM (Ollama/Qwen).
    """
    
    def __init__(self, model_name: str = "qwen2.5-vl"):
        # Model name for Ollama fallback
        self.model_name = model_name
        self.llm = None
        self._setup_llm()
        
    def _setup_llm(self):
        """Initialize the Chat model (OpenAI or Ollama)."""
        if not ChatOllama:
            logger.error("Required libraries (browser-use) not installed.")
            return

        try:
            # 1. Check for OpenAI API Key (Priority: Cloud Model)
            # Check both variable names (standard and the one in our .env)
            api_key = os.getenv("OPEN_AI_API_KEY") or os.getenv("OPENAI_API_KEY")
            
            if api_key and api_key.strip() and not api_key.startswith("sk-proj-xxxx"):
                logger.info("Found OpenAI API Key. Using GPT-4o for Browser Agent.")
                # browser-use ChatOpenAI uses 'model' param, not 'model_name'
                self.llm = ChatOpenAI(
                    model="gpt-4o",
                    temperature=0.0,
                    api_key=api_key
                )
                return

            # 2. Fallback to Local Model (Ollama)
            logger.info(f"No valid OpenAI Key found. Using Local Model: {self.model_name}")
            self.llm = ChatOllama(
                model=self.model_name,
                ollama_options={"temperature": 0.0},
            )
        except Exception as e:
            logger.error(f"Failed to initialize AgentBrowser LLM: {e}")

    async def run_task(self, task_description: str, status_callback: callable = None) -> str:
        """
        Executes a browser task autonomously.
        Returns the final result/answer as a string.
        """
        if not self.llm or not Agent:
            return "Error: Browser Agent dependencies or LLM not available."

        logger.info(f"Starting AgentBrowser task: {task_description}")
        print(f"[DEBUG] run_task called with status_callback={status_callback}")
        
        try:
            # Set timeouts to prevent slow page errors
            # browser-use uses env vars for event timeouts (dynamic via default_factory)
            os.environ["TIMEOUT_ScreenshotEvent"] = "60"
            os.environ["TIMEOUT_NavigationCompleteEvent"] = "60"
            os.environ["TIMEOUT_BrowserStartEvent"] = "60"
            
            # Define step callback to capture reasoning
            async def step_callback(state, output, step_index):
                # DEBUG PRINT
                print(f"\n[DEBUG] step_callback triggered for step {step_index}")
                if status_callback:
                    try:
                        # Extract "Thinking" (Reasoning)
                        if output.current_state.thinking:
                            msg = f"🧠 Thinking: {output.current_state.thinking}"
                            print(f"[DEBUG] Emitting: {msg}")
                            if inspect.iscoroutinefunction(status_callback):
                                await status_callback(msg)
                            else:
                                status_callback(msg)
                        
                        # Extract "Next Goal" (Action)
                        if output.current_state.next_goal:
                            msg = f"🎯 Action: {output.current_state.next_goal}"
                            print(f"[DEBUG] Emitting: {msg}")
                            if inspect.iscoroutinefunction(status_callback):
                                await status_callback(msg)
                            else:
                                status_callback(msg)
                    except Exception as e:
                        logger.error(f"Error in step_callback: {e}")
                        print(f"[DEBUG] Error in step_callback: {e}")

            # Enable headed mode for user visibility
            browser = Browser(headless=False)

            # Create the agent for this specific task
            # We use default browser initialization which works best for local execution
            agent = Agent(
                task=task_description,
                llm=self.llm,
                use_vision=True,  # Enable VLM capabilities!
                browser=browser,
                register_new_step_callback=step_callback
            )
            
            # Run the agent
            # The result is typically the History object or the final result
            history = await agent.run()
            
            # Explicitly close the browser (safely)
            try:
                await browser.close()
            except Exception as close_err:
                logger.warning(f"Browser cleanup warning (non-fatal): {close_err}")
            
            # Extract final result
            # browser-use history returns a list of steps. 
            # We want the final "done" action's output or the last meaningful info.
            # Usually agent.run() returns a History object.
             
            result = history.final_result()
            if not result:
                result = "Task completed (no specific output text returned)."
                
            logger.info(f"AgentBrowser finished. Result: {result}")
            return str(result)
            
        except Exception as e:
            logger.error(f"AgentBrowser execution failed: {e}")
            return f"I encountered an error while browsing: {e}"
