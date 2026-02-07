
import pytest
import os
from unittest.mock import MagicMock, patch

# We allow real imports because the libraries should be installed.
# We will just patch the classes instantiated in the method.
from aria.brains.agent_browser import AgentBrowser

@patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}, clear=True)
def test_agent_browser_uses_openai_when_key_present():
    with patch("aria.brains.agent_browser.ChatOpenAI") as MockOpenAI:
        # Ensure ChatOllama is NOT called
        with patch("aria.brains.agent_browser.ChatOllama") as MockOllama:
            browser = AgentBrowser()
            
            MockOpenAI.assert_called_once()
            call_args = MockOpenAI.call_args[1]
            assert call_args["model"] == "gpt-4o"
            assert call_args["api_key"] == "sk-test-key"
            
            MockOllama.assert_not_called()

@patch.dict(os.environ, {}, clear=True)
def test_agent_browser_uses_ollama_when_no_key():
    with patch("aria.brains.agent_browser.ChatOllama") as MockOllama:
        with patch("aria.brains.agent_browser.ChatOpenAI") as MockOpenAI:
            browser = AgentBrowser()
            
            MockOllama.assert_called_once()
            # Should initialize with default local model
            assert MockOllama.call_args[1]["model"] == "qwen2.5-vl"
            
            MockOpenAI.assert_not_called()
