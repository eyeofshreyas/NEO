
import asyncio
import os
from dotenv import load_dotenv
from aria.brains.agent_browser import AgentBrowser

# Load environment to ensure key is picked up
load_dotenv()

async def main():
    print("--- Verifying AgentBrowser ---")
    
    # Initialize Agent
    agent = AgentBrowser()
    
    # verification
    if hasattr(agent.llm, "openai_api_key"):
         print(f"[OK] LLM initialized as OpenAI (Key present)")
    else:
         print(f"[WARN] LLM initialized as Ollama (Key NOT detected?)")
         
    # Simple Task
    print("Running simple task: 'Go to example.com and read the title'")
    result = await agent.run_task("Go to example.com and return the page title.")
    
    print(f"Result: {result}")

if __name__ == "__main__":
    asyncio.run(main())
