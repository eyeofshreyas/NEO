# Aria

<div align="center">

<img src="electron/renderer/aria_logo.png" alt="Aria Logo" width="220" height="220">

### Your Premium Desktop AI Assistant

*A powerful local-first AI copilot — agentic brain, voice-first, glassmorphism UI*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Electron](https://img.shields.io/badge/Electron-28.0-47848F?style=for-the-badge&logo=electron&logoColor=white)](https://www.electronjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

</div>

---

## ✨ What's New

- 🤖 **Agentic Loop** — Multi-step autonomous planning with self-reflection & heartbeat monitoring
- 🖥️ **Desktop Automation** — Cross-platform UI automation via `pyautogui` + native OS adapters
- 🔍 **Web Search** — Real-time search with result cards displayed directly in chat
- 💧 **Water Reminder** — Smart hydration tracker with configurable intervals
- 🎙️ **Faster-Whisper STT** — Offline speech-to-text, no API required
- 🎨 **Themed Scrollbars** — All scrollbars now match the active color theme
- 📦 **Compact Email UI** — Redesigned email preview card with compact, sharp buttons

---

## 🚀 Features

| Category | Capabilities |
|----------|-------------|
| 🤖 **Agentic AI** | Multi-step planning, tool use, self-reflection, session memory |
| 🧠 **Multi-Model** | GPT-4o, Claude 3.5/3.7 Sonnet, Gemini Pro, **Local Llama 3.2 (Ollama)** |
| 🖥️ **Desktop Automation** | Click, type, screenshot, app launch — Windows/macOS/Linux |
| 🎙️ **Voice Control** | Wake word detection, Faster-Whisper offline STT, Edge-TTS |
| 🔍 **Web Search** | Real-time search with inline source cards |
| 📧 **Email** | Gmail compose, send, and preview with confirmation flow |
| 📅 **Calendar** | Google Calendar reading, event creation, morning briefing |
| 📝 **Notion** | Search, read, and create Notion pages |
| 🎵 **Music Player** | Local file playback, playlist management, voice-controlled |
| 🗂️ **System Control** | Volume, WiFi, Bluetooth, clipboard, screenshots, power |
| 💧 **Water Reminders** | Hydration tracker with smart interval prompts |
| 💾 **Smart Memory** | ChromaDB RAG — semantic search across conversations |
| 👁️ **Computer Vision** | Screen analysis with YOLOv8 + PaddleOCR |
| 🎨 **6 Premium Themes** | Light & dark mode across all themes |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Node.js 18+**
- **Ollama** (for local LLM) — [Download](https://ollama.com/)
- **API Key** — OpenAI, Anthropic, or Google

### Installation

```bash
# Clone repository
git clone https://github.com/shreyass0007/Aria.git
cd ARIA

# Setup Python environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt

# Setup Electron frontend
cd electron
npm install

# Launch Aria
npm start
```

### Environment Setup

Create `.env` in the project root:

```env
# Required — at least one AI provider
OPEN_AI_API_KEY=sk-your-key

# Optional providers
ANTHROPIC_API_KEY=sk-ant-your-key
GOOGLE_API_KEY=your-key

# Integrations
NOTION_API_KEY=your-key
OPENWEATHER_API_KEY=your-key
```

---

## 🤖 Agentic Loop

Aria has a full **agentic reasoning engine** that can plan and execute multi-step tasks autonomously:

```
User Request
    ↓
PlannerBrain (decomposes goal into steps)
    ↓
AgentLoop (executes tools, observes results)
    ↓
ReflectionEngine (checks success, retries on failure)
    ↓
Heartbeat Monitor (ensures agent stays alive)
    ↓
Final Response
```

**Available Agent Tools:**
- `web_search` — real-time internet search
- `shell` — run terminal commands
- `file_read / file_write` — file system access
- `screenshot` — capture and analyze screen
- `browser` — open and interact with URLs
- `email_send` — compose and send emails
- `calendar_read` — check events
- `notion_search` — search knowledge base

---

## 🖥️ Desktop Automation

Aria can **control your computer** directly:

```
"Click the search bar"
"Type 'hello world' in the active window"
"Open Chrome and go to google.com"
"Take a screenshot and describe what you see"
"Move the mouse to the top-right corner"
```

Uses platform-native adapters:
- **Windows** — `pyautogui` + `win32api`
- **macOS** — `pyautogui` + AppleScript
- **Linux** — `pyautogui` + X11

---

## 🎨 Themes

Aria features **6 beautiful themes** with full light/dark mode support and **themed scrollbars** that match the active color:

| Theme | Accent Color | Vibe |
|-------|-------------|------|
| **Violet Dream** | `#6366f1` Purple | Elegant, default |
| **Ocean Breeze** | `#0ea5e9` Blue | Calm, professional |
| **Sunset Glow** | `#f97316` Orange/Pink | Warm, creative |
| **Forest Mist** | `#10b981` Green | Natural, relaxing |
| **Azure** | `#3b82f6` Blue-white | Clean, corporate |
| **Mono** | Black & White | Minimalist, logo-matched |

Access via **Settings → Color Theme**.

---

## 🗣️ Voice Commands

```
"Hey Aria, what's on my calendar today?"
"Open VS Code"
"Set volume to 50%"
"Play my playlist"
"Search the web for latest AI news"
"Send an email to john@example.com about the meeting"
"What's the weather like?"
"Search notion for project notes"
"Create a file called notes.txt on the desktop"
"Take a screenshot"
"Enable Deep Work mode"
"Remind me to drink water every 30 minutes"
"Open Jupyter Notebook"
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│           Electron Frontend (Renderer)       │
│  Glassmorphism UI · 6 Themes · Music Player │
└─────────────────┬───────────────────────────┘
                  │ HTTP/REST + WebSocket
┌─────────────────▼───────────────────────────┐
│           FastAPI Backend                    │
│   25+ endpoints · APScheduler · WebSocket   │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│           Aria Core Engine                   │
│  ┌──────────┐ ┌──────────┐ ┌─────────────┐  │
│  │ Agent    │ │ Planner  │ │ Reflection  │  │
│  │ Loop     │ │ Brain    │ │ Engine      │  │
│  └──────────┘ └──────────┘ └─────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌─────────────┐  │
│  │ ChromaDB │ │ Calendar │ │  Desktop    │  │
│  │   RAG    │ │ Manager  │ │  Executor   │  │
│  └──────────┘ └──────────┘ └─────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌─────────────┐  │
│  │ TTS/STT  │ │  Email   │ │   Notion    │  │
│  │ Manager  │ │ Manager  │ │   Manager   │  │
│  └──────────┘ └──────────┘ └─────────────┘  │
└─────────────────────────────────────────────┘
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/greeting` | Time-based greeting |
| `GET` | `/briefing` | Morning briefing |
| `POST` | `/message` | Process message (agentic) |
| `GET` | `/models/available` | List AI models |
| `POST` | `/models/set` | Switch model |
| `GET` | `/conversations` | List conversations |
| `DELETE` | `/conversations/{id}` | Delete conversation |
| `POST` | `/voice/start` | Start voice input |
| `POST` | `/tts/speak` | Text-to-speech |
| `GET` | `/notifications` | Notification stream |
| `POST` | `/email/send` | Send email |
| `GET` | `/briefing` | Calendar + weather summary |
| `GET` | `/system/analyze-screen` | Computer vision analysis |
| `POST` | `/music/play` | Play music |

---

## 🔧 Configuration

### AI Models
Switch via the Electron UI dropdown or `POST /models/set`:
- `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`
- `claude-3-5-sonnet`, `claude-3-7-sonnet`, `claude-haiku`
- `gemini-pro`, `gemini-flash`
- `llama3.2` (Local via Ollama — no API key needed)

### Wake Word
```python
# aria/aria_core.py
self.wake_word = "aria"  # or "neo", "jarvis", etc.
```

### Speech Engine (Offline STT)
```python
# tiny, base, small, medium, large-v2
model_size = "base"  # balance of speed vs accuracy
```

### Water Reminders
```python
# water_config.json
{ "interval_minutes": 30, "enabled": true }
```

---

## 📚 Documentation

- [User Manual](ARIA_USER_MANUAL.md)
- [Full Documentation](FULL_DOCUMENTATION.md)
- [Google Calendar Setup](GOOGLE_CALENDAR_SETUP.md)
- [Notion Setup](NOTION_SETUP.md)
- [System Control Guide](SYSTEM_CONTROL_GUIDE.md)

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Shreyas** — [@shreyass0007](https://github.com/shreyass0007)

---

<div align="center">

**Made with ❤️ by Shreyas**

⭐ Star this repo if you find it helpful!

</div>
