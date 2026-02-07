import asyncio
import os
import sys
import codecs

# Force UTF-8 for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from unittest.mock import MagicMock
import logging

from aria.brains.agent_browser import AgentBrowser

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_agent_callbacks")

async def verification_callback(msg: str):
    print(f"\n[CALLBACK RECEIVED]: {msg}")

async def main():
    print("--- Verifying AgentBrowser Callbacks ---")
    
    # Initialize AgentBrowser
    # It will use local LLM if no key, or OpenAI if key present (from .env)
    agent = AgentBrowser()
    
    print(f"Agent initialized with LLM: {agent.llm.model_name if hasattr(agent.llm, 'model_name') else 'Unknown'}")
    
    task = "Go to amazon.com, search for 'NVIDIA RTX 4090', and tells me the price of the first result."
    print(f"Running task: '{task}'")
    
    try:
        # Run task with the verification callback
        result = await agent.run_task(task, status_callback=verification_callback)
        
        print("\n--- Task Complete ---")
        print(f"Result: {result}")
        print("---------------------")
        
    except Exception as e:
        logger.error(f"Task failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
