import asyncio
import os
import sys
import logging

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Configure logging to suppress noisy libraries but keep our debugs
logging.basicConfig(level=logging.ERROR)
# browser_use logger is quite chatty, keep it at INFO or ERROR
logging.getLogger("browser_use").setLevel(logging.ERROR)

from aria.brains.agent_browser import AgentBrowser

# Force UTF-8 for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

async def console_status_callback(msg: str):
    """Simulates the UI update by printing to console with color."""
    # ANSI colors: Blue for Thinking, Green for Action
    if "Thinking" in msg:
        print(f"\033[94m{msg}\033[0m") # Blue
    elif "Action" in msg:
        print(f"\033[92m{msg}\033[0m") # Green
    else:
        print(f"[STATUS] {msg}")

async def main():
    print("=========================================================")
    print("   ARIA Browser Agent - Reasoning & Status Validator")
    print("=========================================================")
    print("This script runs the AgentBrowser and displays all 'Thinking'")
    print("and 'Action' updates in real-time, just like the UI.")
    print("---------------------------------------------------------")
    
    agent = AgentBrowser()
    model_name = agent.llm.model_name if hasattr(agent.llm, 'model_name') else getattr(agent.llm, 'model', 'Unknown')
    print(f"Loaded Agent with Model: {model_name}")
    print("---------------------------------------------------------")

    while True:
        try:
            user_prompt = input("\nEnter a task prompt (or 'q' to quit): ").strip()
            if user_prompt.lower() in ('q', 'quit', 'exit'):
                break
            
            if not user_prompt:
                continue
                
            print(f"\n🚀 Starting Task: '{user_prompt}'\n")
            
            # Run the task with our console callback
            result = await agent.run_task(user_prompt, status_callback=console_status_callback)
            
            print("\n✅ Task Complete!")
            print("----------------- RESULT -----------------")
            print(result)
            print("------------------------------------------")
            
        except KeyboardInterrupt:
            print("\nValidation interrupted.")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
