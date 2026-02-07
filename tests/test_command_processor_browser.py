
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock
from aria.command_processor import CommandProcessor

@pytest.mark.asyncio
async def test_handle_web_open_uses_browser():
    # Mock dependencies
    mock_tts = MagicMock()
    mock_executor = MagicMock()
    mock_executor.execute_plan = AsyncMock(return_value=True)
    
    # Create processor with partial mocks
    # We only need it to have tts_manager and executor for this test
    processor = CommandProcessor(
        tts_manager=mock_tts,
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
    
    # Inject our mock executor (since __init__ creates a real one)
    processor.executor = mock_executor
    
    # Test
    await processor.handle_web_open("open google", "web_open", {"url": "https://google.com"})
    
    # Verify executor was called with correct plan
    mock_executor.execute_plan.assert_called_once()
    call_args = mock_executor.execute_plan.call_args[0][0]
    assert call_args["actions"][0]["action"] == "browser_open"
    assert call_args["actions"][0]["params"]["url"] == "https://google.com"
