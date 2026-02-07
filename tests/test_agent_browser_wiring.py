
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock

# Mock dependencies before importing CommandProcessor
# because it tries to import browser-use and playwright immediately
import sys
sys.modules['browser_use'] = MagicMock()
sys.modules['langchain_ollama'] = MagicMock()

from aria.command_processor import CommandProcessor
from aria.brains.agent_browser import AgentBrowser

@pytest.mark.asyncio
async def test_shopping_task_uses_agent_browser():
    # Mock mocks
    mock_agent_instance = MagicMock()
    mock_agent_instance.run = AsyncMock(return_value=MagicMock(final_result=lambda: "I found the iPhone price is $999"))
    
    # We need to mock Agent in agent_browser.py
    with pytest.MonkeyPatch.context() as m:
        m.setattr("aria.brains.agent_browser.Agent", MagicMock(return_value=mock_agent_instance))
        m.setattr("aria.brains.agent_browser.ChatOllama", MagicMock())
        
        # Create processor with mocked dependencies
        processor = CommandProcessor(
            tts_manager=MagicMock(),
            app_launcher=MagicMock(),
            brain=MagicMock(),
            calendar=MagicMock(),
            notion=MagicMock(),
            automator=MagicMock(),
            system_control=MagicMock(),
            command_classifier=MagicMock(),
            file_manager=MagicMock(),
            weather_manager=MagicMock(),
            clipboard_screenshot=MagicMock(),
            system_monitor=MagicMock(),
            email_manager=MagicMock(),
            greeting_service=MagicMock(),
            music_manager=MagicMock(),
            memory_manager=MagicMock()
        )
        
        # Override the agent_browser instance with one that has our mocks
        # Actually proper way: verifying calls
        mock_browser = MagicMock()
        mock_browser.run_task = AsyncMock(return_value="The price is $799")
        processor.agent_browser = mock_browser
        
        # Run
        result = await processor.handle_shopping_task("buy xbox", "shopping_task", {})
        
        # Verify
        mock_browser.run_task.assert_called_once()
        assert "xbox" in mock_browser.run_task.call_args[0][0] # Check query is in task
        assert result == "The price is $799"
