"""
aria/agent/vision_agent.py

VisionAgent: A Claude-style "see → decide → act → repeat" GUI automation loop.

Priority order for vision LLM:
  1. Gemini 2.0 Flash (Google) — fastest, free tier, excellent vision
  2. GPT-4o (OpenAI)           — best accuracy, paid
  3. LLaVA via Ollama          — local/offline fallback

Architecture:
    goal
      → screenshot()
      → vision_llm.decide(screenshot, goal, history)
          → { action, params, thought, done }
      → execute_action()
      → loop until done=True or max_steps reached
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger("aria.agent.vision_agent")


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VisionStep:
    """A single step in the vision-loop execution trace."""
    step_num: int
    thought: str
    action: str
    params: dict
    success: bool
    message: str = ""


@dataclass
class VisionResult:
    """Final result returned by VisionAgent.run()."""
    goal: str
    success: bool
    steps: list[VisionStep] = field(default_factory=list)
    provider_used: str = ""
    total_steps: int = 0
    error: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Vision LLM providers
# ─────────────────────────────────────────────────────────────────────────────

class VisionProvider:
    """
    Wraps a vision-capable LLM to decide the next GUI action given a screenshot.
    """

    SYSTEM_PROMPT = """You are a precise GUI automation agent controlling a real Windows computer.
You see ACTUAL screenshots with a coordinate grid overlay AND an OCR text dump of visible text.
Your job: decide the SINGLE NEXT ACTION to accomplish the goal.

== COORDINATE GRID ==
The screenshot has labeled grid markers every 100px (e.g. "(400,300)").
When clicking, READ coordinates FROM the nearest grid label to the target element.
NEVER invent or guess coordinates — interpolate between the two nearest grid labels.

== OCR TEXT DUMP ==
Below the goal you will see "[OCR Text]:" listing ALL text currently visible on screen.
Use this to verify what is ACTUALLY on screen. If the text dump does NOT contain a word
or label, then that element is NOT visible — do NOT claim you see it.

== RESPONSE FORMAT ==
Respond ONLY with valid JSON, no markdown, no extra text:
{
  "thought": "I see [exact text from OCR dump]. The target element is near grid (X,Y).",
  "action": "<action_name>",
  "params": { <action parameters> },
  "done": false
}

== AVAILABLE ACTIONS (in order of preference) ==
- click_ui:     { "name": "<element_name>" }                 — BEST: click via Windows Accessibility API (100% accurate)
- click_element: { "app": "<app>", "element": "<name>" }     — FAST: click a known UI element by pre-trained position
- click_text:   { "text": "<visible_text>" }                 — click on a text/label found via OCR
- click:        { "x": <int>, "y": <int> }                  — left-click at pixel (use grid labels!)
- double_click: { "x": <int>, "y": <int> }                  — double-click
- right_click:  { "x": <int>, "y": <int> }                  — right-click
- type:         { "text": "<string>" }                       — type text into focused element
- press:        { "key": "<key>" }                           — e.g. enter, tab, escape, ctrl+c, win
- scroll:       { "direction": "up|down", "amount": <int> }  — scroll wheel
- screenshot:   {}                                            — just observe, take no action
- done:         {}                                            — ONLY when goal is visually confirmed

== CRITICAL RULES ==
1. PREFER click_ui > click_element > click_text > click (most reliable first).
   If LIVE UI ELEMENTS section lists your target, you MUST use click_ui. No exceptions.
   Example: to click a button labeled "Send", use: click_ui {"name": "Send"}
2. ONLY reference text/elements that appear in the OCR dump or LIVE UI ELEMENTS. If it's not listed, it's not on screen.
3. VERIFY before acting: quote the EXACT text you see from the OCR dump in your thought.
4. NEVER use 'screenshot' two times in a row. After observing, you MUST act.
5. Only say 'done' when you can SEE the completed result on screen IN THE TARGET APP (not in Aria's window).
6. If you don't see the expected app, use Windows Search: press 'win', then type the app name.
7. If clicking a coordinate fails (NO change), NEVER click the same area again. Use click_ui or click_text instead.
8. NEVER output anything outside the JSON block.
9. When told 'NO change detected', the last action FAILED. Try a COMPLETELY DIFFERENT action and coordinates.
10. BE DECISIVE — act immediately, do not take extra screenshots to 'observe'. You already have OCR text and UI elements.
11. If LIVE UI ELEMENTS are available, ALWAYS prefer click_ui over coordinate clicking.
12. If you see 'Aria' or 'Aria - AI Assistant' in the title bar, you are looking at ARIA'S OWN WINDOW, NOT the target app. The task is NOT done. You must switch to the target app first.
"""

    def __init__(self, name: str, call_fn: Callable[[str, str], str]):
        self.name = name
        self._call = call_fn

    def decide(self, screenshot_b64: str, goal: str, history: list,
              screen_size: tuple = (1920, 1080), stuck_hint: str = "",
              ocr_text: str = "", screen_changed: bool = True) -> dict:
        """
        Given an annotated screenshot (base64) + goal + action history,
        returns the next action as a parsed dict.
        """
        # Build history string for context
        history_str = ""
        if history:
            history_lines = []
            for s in history[-5:]:
                status = "✓" if s.success else "✗"
                history_lines.append(f"Step {s.step_num} [{status}] {s.action}({s.params}): {s.thought}")
            history_str = "\nPrevious steps (verify each one worked before continuing):\n" + "\n".join(history_lines)

        w, h = screen_size
        user_prompt = (
            f"Screen resolution: {w}x{h} pixels.\n"
            f"Goal: {goal}"
            f"{history_str}\n\n"
        )

        # OCR context — ground truth about what's on screen
        if ocr_text:
            # Truncate to ~500 chars to avoid token bloat
            trimmed = ocr_text[:500].strip()
            user_prompt += f"[OCR Text visible on screen]:\n{trimmed}\n\n"

        # Screen change feedback
        if not screen_changed and history:
            user_prompt += (
                "⚠️ IMPORTANT: The screen did NOT change after your last action. "
                "Your previous action had NO effect. Try a DIFFERENT approach.\n\n"
            )

        if stuck_hint:
            user_prompt += f"\n\n⚠️ NOTICE: {stuck_hint}\n\n"
        user_prompt += (
            f"Look at the screenshot and the OCR text dump. "
            f"What do you ACTUALLY see? What is the single next action?"
        )

        raw = self._call(screenshot_b64, user_prompt)

        # Parse JSON, stripping markdown fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]

        return json.loads(cleaned.strip())


# ─────────────────────────────────────────────────────────────────────────────
# Provider factory functions
# ─────────────────────────────────────────────────────────────────────────────

def _make_gemini_provider(api_key: str) -> Optional[VisionProvider]:
    """Create a Gemini 2.0 Flash vision provider."""
    try:
        import google.generativeai as genai  # type: ignore[import]
        genai.configure(api_key=api_key)

        def call(screenshot_b64: str, user_prompt: str) -> str:
            model = genai.GenerativeModel(
                model_name="gemini-2.0-flash",
                system_instruction=VisionProvider.SYSTEM_PROMPT,
            )
            image_part = {
                "mime_type": "image/png",
                "data": base64.b64decode(screenshot_b64),
            }
            response = model.generate_content([user_prompt, image_part])
            return response.text

        logger.info("✅ Gemini 2.0 Flash vision provider ready")
        return VisionProvider("Gemini 2.0 Flash", call)
    except Exception as e:
        logger.warning("Gemini provider unavailable: %s", e)
        return None


def _make_openai_provider(api_key: str) -> Optional[VisionProvider]:
    """Create a GPT-4o vision provider."""
    try:
        from openai import OpenAI  # type: ignore[import]
        client = OpenAI(api_key=api_key)

        def call(screenshot_b64: str, user_prompt: str) -> str:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": VisionProvider.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{screenshot_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ],
                max_tokens=512,
            )
            return response.choices[0].message.content

        logger.info("✅ GPT-4o vision provider ready")
        return VisionProvider("GPT-4o", call)
    except Exception as e:
        logger.warning("GPT-4o provider unavailable: %s", e)
        return None


def _make_ollama_provider(base_url: str, model: str = "llava") -> Optional[VisionProvider]:
    """Create a LLaVA (Ollama) local vision provider."""
    try:
        import requests  # noqa: F401 — just check it's available

        def call(screenshot_b64: str, user_prompt: str) -> str:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": VisionProvider.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [screenshot_b64],
                    },
                ],
                "stream": False,
            }
            resp = __import__("requests").post(
                f"{base_url}/api/chat",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]

        logger.info("✅ LLaVA (Ollama) vision provider ready (model=%s)", model)
        return VisionProvider(f"LLaVA ({model})", call)
    except Exception as e:
        logger.warning("LLaVA Ollama provider unavailable: %s", e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# VisionAgent
# ─────────────────────────────────────────────────────────────────────────────

class VisionAgent:
    """
    Claude-style computer-use agent for ARIA.

    Implements a screenshot → vision-LLM → action → repeat loop.
    Tries providers in priority order:
      1. Gemini 2.0 Flash
      2. GPT-4o
      3. LLaVA (Ollama — local)
    """

    DEFAULT_MAX_STEPS = 30
    STEP_PAUSE = 1.5  # seconds between steps — allow UI to settle after each action

    def __init__(
        self,
        adapter=None,        # WindowsAdapter (or platform adapter)
        vision_manager=None, # VisionManager for screenshots
        max_steps: int = DEFAULT_MAX_STEPS,
        on_step: Optional[Callable[[VisionStep], None]] = None,
    ):
        self.adapter = adapter
        self.vision_manager = vision_manager
        self.max_steps = max_steps
        self.on_step = on_step  # Optional callback per step (for UI updates)

        # Load environment / brain config
        from dotenv import load_dotenv
        load_dotenv()
        self._google_api_key = os.getenv("GOOGLE_API_KEY", "")
        self._openai_api_key = os.getenv("OPEN_AI_API_KEY", "")
        self._ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._ollama_vision_model = os.getenv("LOCAL_VISION_MODEL", "llava")

        self._provider: Optional[VisionProvider] = None

        # Load pre-trained UI layout knowledge
        self._ui_layouts: dict = {}
        self._load_ui_layouts()

        # Vision learning memory — remembers past successes and failures
        from aria.agent.vision_memory import VisionMemory
        self._memory = VisionMemory()

        # Windows UI Automation (pywinauto) — exact element detection
        # Wrapped in try/except: COM issues must never crash the agent
        try:
            from aria.agent.ui_automation import UIAutomation
            self._uia = UIAutomation()
        except Exception as e:
            logger.warning("UIAutomation init failed (non-fatal): %s", e)
            self._uia = None

    # ------------------------------------------------------------------
    # UI Layout Knowledge Base
    # ------------------------------------------------------------------

    def _load_ui_layouts(self):
        """Load pre-trained UI element positions from ui_layouts.json."""
        try:
            # Try relative to project root
            candidates = [
                os.path.join(os.path.dirname(__file__), "..", "..", "backend", "data", "ui_layouts.json"),
                os.path.join(os.getcwd(), "backend", "data", "ui_layouts.json"),
            ]
            for path in candidates:
                path = os.path.abspath(path)
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        self._ui_layouts = json.load(f)
                    # Remove metadata keys
                    self._ui_layouts.pop("_description", None)
                    logger.info("🧠 Loaded UI layouts for %d apps: %s",
                                len(self._ui_layouts),
                                ", ".join(self._ui_layouts.keys()))
                    return
            logger.info("UI layouts file not found — click_element disabled.")
        except Exception as e:
            logger.warning("Failed to load UI layouts: %s", e)

    def _get_layout_context(self, goal: str) -> str:
        """
        Return a cheat-sheet of known UI element positions for apps
        mentioned in the goal. Injected into the vision prompt so the
        LLM can use click_element directly.
        """
        if not self._ui_layouts:
            return ""

        goal_lc = goal.lower()
        context_parts = []

        for app_key, layout in self._ui_layouts.items():
            if app_key in goal_lc:
                app_name = layout.get("app_name", app_key)
                elements = layout.get("elements", {})
                tips = layout.get("tips", [])

                lines = [f"\n== KNOWN UI ELEMENTS for {app_name} =="]
                lines.append(f"Use click_element {{\"app\": \"{app_key}\", \"element\": \"<name>\"}} to click these:")
                for name, info in elements.items():
                    desc = info.get("description", "")
                    lines.append(f"  - {name}: {desc}")

                if tips:
                    lines.append("Tips:")
                    for tip in tips:
                        lines.append(f"  • {tip}")

                context_parts.append("\n".join(lines))

        return "\n".join(context_parts)

    def _click_element(self, app: str, element: str) -> tuple[bool, str]:
        """
        Click a known UI element using pre-trained relative coordinates.
        Converts relative (0-1) to absolute pixels based on screen size.
        """
        if not self._ui_layouts:
            return False, "No UI layout data loaded."

        layout = self._ui_layouts.get(app.lower())
        if not layout:
            return False, f"No layout known for app '{app}'."

        elements = layout.get("elements", {})
        elem = elements.get(element)
        if not elem:
            available = ", ".join(elements.keys())
            return False, f"Unknown element '{element}' for {app}. Available: {available}"

        w, h = self._get_screen_size()
        x = int(elem["rx"] * w)
        y = int(elem["ry"] * h)

        logger.info(
            "⚡ click_element: %s.%s → (%d, %d) [from rx=%.2f, ry=%.2f on %dx%d]",
            app, element, x, y, elem["rx"], elem["ry"], w, h
        )

        if self.adapter:
            self.adapter.click(x, y)
            return True, f"click_element: clicked {app}.{element} at ({x},{y})"

        return False, "No adapter configured."

    # ------------------------------------------------------------------
    # Provider selection (lazy, with fallback)
    # ------------------------------------------------------------------

    def _get_provider(self) -> VisionProvider:
        """Return the first available vision provider in priority order."""
        if self._provider:
            return self._provider

        providers_to_try = [
            # 1. Gemini 2.0 Flash — free, fast
            lambda: _make_gemini_provider(self._google_api_key) if self._google_api_key else None,
            # 2. GPT-4o — best quality
            lambda: _make_openai_provider(self._openai_api_key) if self._openai_api_key else None,
            # 3. LLaVA — local offline fallback
            lambda: _make_ollama_provider(self._ollama_base_url, self._ollama_vision_model),
        ]

        for factory in providers_to_try:
            provider = factory()
            if provider:
                self._provider = provider
                logger.info("🎯 Using vision provider: %s", provider.name)
                return provider

        raise RuntimeError(
            "No vision LLM available. Set GOOGLE_API_KEY, OPEN_AI_API_KEY, "
            "or ensure Ollama is running with LLaVA installed."
        )

    def reset_provider(self):
        """Force re-selection of provider on next call (useful after key updates)."""
        self._provider = None

    # ------------------------------------------------------------------
    # Screenshot capture
    # ------------------------------------------------------------------

    def _annotate_screenshot(self, img) -> "PIL.Image.Image":
        """
        Draw a high-density coordinate grid on the screenshot.
        Grid lines every 100px with bold 18px labels for reliable model reading.
        """
        try:
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(img)
            w, h = img.size
            step = 100  # 100px grid — 4x denser than before

            # Semi-transparent grid lines
            grid_color = (100, 100, 255, 60)
            label_bg = (0, 0, 0, 200)
            label_fg = (255, 255, 100)  # bright yellow on black — max contrast

            # Draw vertical lines
            for x in range(0, w, step):
                draw.line([(x, 0), (x, h)], fill=grid_color, width=1)
            # Draw horizontal lines
            for y in range(0, h, step):
                draw.line([(0, y), (w, y)], fill=grid_color, width=1)

            # Label every 200px intersection (not every 100px — too cluttered)
            try:
                font = ImageFont.truetype("arial.ttf", 18)
            except Exception:
                font = ImageFont.load_default()

            for x in range(0, w, 200):
                for y in range(0, h, 200):
                    label = f"({x},{y})"
                    draw.rectangle([x+1, y+1, x+85, y+22], fill=label_bg)
                    draw.text((x+3, y+2), label, fill=label_fg, font=font)

            return img
        except Exception as e:
            logger.debug("Grid annotation failed (non-fatal): %s", e)
            return img

    def _capture_screenshot_b64(self) -> str:
        """Capture full screen with coordinate grid overlay, return as base64 PNG."""
        if self.vision_manager:
            raw_b64 = self.vision_manager.capture_screen_base64()
            # Annotate the captured image
            try:
                img_bytes = base64.b64decode(raw_b64)
                from PIL import Image
                img = Image.open(io.BytesIO(img_bytes))
                img = self._annotate_screenshot(img)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return base64.b64encode(buf.getvalue()).decode("utf-8")
            except Exception as e:
                logger.debug("Annotation failed, using raw screenshot: %s", e)
                return raw_b64

        # Fallback: use pyautogui directly
        import pyautogui
        img = pyautogui.screenshot()
        img = self._annotate_screenshot(img)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _get_screen_size(self) -> tuple:
        """Return (width, height) of the primary monitor."""
        try:
            import pyautogui
            return pyautogui.size()
        except Exception:
            return (1920, 1080)

    # ------------------------------------------------------------------
    # OCR helpers
    # ------------------------------------------------------------------

    def _ocr_screen_text(self) -> str:
        """
        Extract all visible text from current screen via Tesseract OCR.
        Returns a plain text dump of everything on screen.
        """
        try:
            if self.vision_manager:
                import pyautogui
                import pytesseract
                screen = pyautogui.screenshot()
                text = pytesseract.image_to_string(screen)
                return text.strip()
        except Exception as e:
            logger.debug("OCR text extraction failed: %s", e)
        return ""

    def _ocr_find_and_click(self, text: str) -> tuple[bool, str]:
        """
        Find text on screen via OCR and click its center.
        Uses VisionManager.find_text() for precise coordinate detection.
        Returns (success, message).
        """
        if not self.vision_manager:
            return False, "No VisionManager available for OCR."

        try:
            coords = self.vision_manager.find_text(text, fuzzy=True)
            if coords:
                x, y = coords
                logger.info("🎯 OCR found '%s' at (%d, %d) — clicking", text, x, y)
                if self.adapter:
                    self.adapter.click(x, y)
                return True, f"click_text: found '{text}' at ({x},{y}) via OCR and clicked."
            else:
                logger.warning("🔍 OCR could not find '%s' on screen", text)
                return False, f"click_text: text '{text}' not found on screen via OCR."
        except Exception as e:
            logger.error("click_text OCR failed: %s", e)
            return False, f"click_text error: {e}"

    def _compare_screenshots(self, before_b64: str, after_b64: str) -> float:
        """
        Compare two screenshots and return the percentage of pixels that changed.
        0.0 = identical, 1.0 = completely different.
        """
        try:
            from PIL import Image
            import numpy as np
            img1 = Image.open(io.BytesIO(base64.b64decode(before_b64)))
            img2 = Image.open(io.BytesIO(base64.b64decode(after_b64)))
            # Resize to same size if needed
            if img1.size != img2.size:
                img2 = img2.resize(img1.size)
            arr1 = np.array(img1.convert("L"))  # grayscale
            arr2 = np.array(img2.convert("L"))
            diff = np.abs(arr1.astype(float) - arr2.astype(float))
            changed_pixels = np.sum(diff > 15)  # threshold: >15 intensity change
            total_pixels = diff.size
            change_ratio = changed_pixels / total_pixels
            return change_ratio
        except Exception as e:
            logger.debug("Screenshot comparison failed: %s", e)
            return 1.0  # assume changed if we can't compare

    # ------------------------------------------------------------------
    # Action execution
    # ------------------------------------------------------------------

    def _execute_action(self, action: str, params: dict) -> tuple[bool, str]:
        """
        Execute a single action using the platform adapter.
        Returns (success, message).
        """
        try:
            if action == "done":
                return True, "Goal achieved."

            if action == "screenshot":
                return True, "Observed screen (no action taken)."

            if not self.adapter:
                return False, "No adapter configured."

            # ── Windows UI Automation click (most reliable) ────────
            if action == "click_ui":
                name = params.get("name", "")
                ctrl_type = params.get("control_type", None)
                try:
                    if self._uia and self._uia.available:
                        return self._uia.click_by_name(name, ctrl_type)
                except Exception as e:
                    logger.warning("click_ui UIA failed (falling back to OCR): %s", e)
                # Fallback to OCR
                logger.info("click_ui fallback → click_text")
                return self._ocr_find_and_click(name)

            # ── Known-element click (fastest: pre-trained positions) ────
            if action == "click_element":
                return self._click_element(
                    params.get("app", ""), params.get("element", "")
                )

            # ── OCR-anchored click (preferred for text targets) ────────
            if action == "click_text":
                return self._ocr_find_and_click(params.get("text", ""))

            if action == "click":
                self.adapter.click(params["x"], params["y"])
            elif action == "double_click":
                self.adapter.double_click(params["x"], params["y"])
            elif action == "right_click":
                self.adapter.right_click(params["x"], params["y"])
            elif action == "type":
                self.adapter.type_text(params["text"])
            elif action == "press":
                self.adapter.press_key(params["key"])
            elif action == "scroll":
                self.adapter.scroll(params.get("direction", "down"), params.get("amount", 3))
            else:
                return False, f"Unknown action: {action}"

            return True, f"{action} executed."

        except Exception as e:
            logger.error("Action '%s' failed: %s", action, e)
            return False, str(e)

    # ------------------------------------------------------------------
    # Pre-flight: generic intent-based app setup before vision loop
    # ------------------------------------------------------------------

    # ── Known app → executable/search name mappings ─────────────────────────
    _APP_ALIASES: dict = {
        "chrome": "google chrome", "firefox": "firefox", "edge": "microsoft edge",
        "notepad": "notepad", "notepad++": "notepad++", "vscode": "visual studio code",
        "vs code": "visual studio code", "word": "microsoft word",
        "excel": "microsoft excel", "powerpoint": "microsoft powerpoint",
        "spotify": "spotify", "vlc": "vlc", "paint": "paint",
        "calculator": "calculator", "settings": "settings",
        "file explorer": "file explorer", "explorer": "file explorer",
        "photos": "microsoft photos", "weather": "weather",
        "task manager": "task manager",
    }

    # ── Search engine URL templates ──────────────────────────────────────────
    _SEARCH_ENGINES: dict = {
        "google": "https://www.google.com/search?q={}",
        "youtube": "https://www.youtube.com/results?search_query={}",
        "reddit": "https://www.reddit.com/search/?q={}",
        "bing":   "https://www.bing.com/search?q={}",
        "amazon": "https://www.amazon.com/s?k={}",
        "github": "https://github.com/search?q={}",
        "twitter": "https://twitter.com/search?q={}",
    }

    def _run_preflight(self, goal: str) -> list:
        """
        Deterministically set up the environment before the vision loop.

        Detects goal intent and handles:
          MESSAGING  → open app + Ctrl+F search contact + click input + type message
          BROWSER_URL→ open browser + navigate to URL
          WEB_SEARCH → open browser + navigate to search results URL
          GENERIC_APP→ open app via Windows Search + maximize

        Returns a list of VisionStep records included in the execution trace.
        """
        import re as _re
        import urllib.parse
        pre_steps = []

        if not self.adapter:
            return pre_steps

        goal_lc = goal.lower()

        # Helper to record a step in the trace
        def _rec(thought: str, action: str, params: dict):
            pre_steps.append(VisionStep(
                step_num=-(len(pre_steps) + 1),
                thought=thought, action=action, params=params,
                success=True, message="Pre-flight.",
            ))

        # Helper: open any app via Windows Search
        def _open_app(name: str, wait: float = 3.0):
            search_name = self._APP_ALIASES.get(name.lower(), name)
            logger.info("🚀 Pre-flight P-open: Windows Search → '%s'", search_name)
            self.adapter.press_key("win")
            time.sleep(0.8)
            self.adapter.type_text(search_name)
            time.sleep(1.5)
            self.adapter.press_key("enter")
            time.sleep(wait)
            _rec(f"Opened '{search_name}' via Windows Search.", "press", {"key": "win"})

        # Helper: maximize the active window
        def _maximize():
            self.adapter.press_key("win+up")
            time.sleep(0.4)
            _rec("Maximized active window.", "press", {"key": "win+up"})

        # ════════════════════════════════════════════════════════════════════
        # INTENT 1: MESSAGING — WhatsApp/Telegram/Teams etc.
        # ════════════════════════════════════════════════════════════════════
        _MSG_APPS = ["whatsapp", "telegram", "signal", "teams", "slack", "discord"]
        # Fuzzy matching: handle common typos and abbreviations
        _APP_TYPOS = {
            "whatsap": "whatsapp", "watsapp": "whatsapp", "watsap": "whatsapp",
            "whatapp": "whatsapp", "wa ": "whatsapp", "whats app": "whatsapp",
            "telegra": "telegram", "tg ": "telegram",
            "disc ": "discord", "disord": "discord",
            "team ": "teams",
        }
        matched_msg_app = next((a for a in _MSG_APPS if a in goal_lc), None)
        if not matched_msg_app:
            for typo, correct in _APP_TYPOS.items():
                if typo in goal_lc:
                    matched_msg_app = correct
                    break

        if matched_msg_app:
            # Parse: contact name + message text
            contact_match = (
                _re.search(r'(?:to|for|with)\s+([\w]+)(?=\s+(?:and|a\s+message|saying|to\s+say)|$)',
                           goal, _re.IGNORECASE)
                or _re.search(r'\bto\s+([A-Z][a-z]+)', goal)
                or _re.search(r'\bto\s+([\w]+)', goal, _re.IGNORECASE)
            )
            contact_name = contact_match.group(1).strip() if contact_match else ""

            msg_match = _re.search(
                r'(?:say|saying|message|send)[:\s]+["\']?([^"\']+?)["\']?'
                r'(?:\s+to\s+\w+|$)',
                goal, _re.IGNORECASE
            )
            contact_name = contact_match.group(1).strip() if contact_match else ""

            logger.info(
                "Pre-flight MESSAGING: app=%s  contact='%s'",
                matched_msg_app, contact_name
            )

            # P1: Open messaging app
            _open_app(matched_msg_app, wait=3.0)
            _maximize()

            # P2: Find contact via Ctrl+F search
            if contact_name:
                logger.info("P2: Ctrl+F search for '%s'", contact_name)
                self.adapter.press_key("ctrl+f")
                time.sleep(0.8)
                self.adapter.type_text(contact_name)
                time.sleep(1.5)
                _rec(f"Searched for contact '{contact_name}'.", "press", {"key": "ctrl+f"})

                # P3: Open first result (direct chat/profile)
                self.adapter.press_key("enter")
                time.sleep(1.5)
                _rec(f"Opened '{contact_name}' chat/profile.", "press", {"key": "enter"})

            # P4: Detect task intent and execute pre-trained recipe if available
            #     This completes the task DETERMINISTICALLY without vision loop
            goal_lc_strip = goal_lc
            app_layout = self._ui_layouts.get(matched_msg_app, {})
            task_recipes = app_layout.get("task_recipes", {})
            elements = app_layout.get("elements", {})
            screen_w, screen_h = self._get_screen_size()

            # Find matching recipe by checking trigger words against goal
            matched_recipe = None
            matched_recipe_name = None
            # Check video_call before voice_call (video is more specific)
            recipe_priority = ["video_call", "voice_call", "send_message"]
            for recipe_name in recipe_priority:
                recipe = task_recipes.get(recipe_name)
                if recipe:
                    triggers = recipe.get("trigger_words", [])
                    if any(t in goal_lc_strip for t in triggers):
                        matched_recipe = recipe
                        matched_recipe_name = recipe_name
                        break

            if matched_recipe:
                logger.info(
                    "🎯 Pre-flight RECIPE '%s': %s (%d steps)",
                    matched_recipe_name,
                    matched_recipe.get("description", ""),
                    len(matched_recipe.get("steps", [])),
                )

                # Extract message text for send_message recipe
                msg_text = ""
                if matched_recipe_name == "send_message" and msg_match:
                    msg_text = msg_match.group(1).strip()

                for recipe_step in matched_recipe.get("steps", []):
                    step_action = recipe_step.get("action", "")
                    step_wait = recipe_step.get("wait", 0.5)
                    step_desc = recipe_step.get("description", "")

                    if step_action == "click_element":
                        elem_name = recipe_step.get("element", "")
                        elem = elements.get(elem_name)
                        if elem:
                            x = int(elem["rx"] * screen_w)
                            y = int(elem["ry"] * screen_h)
                            logger.info("🎯 Recipe click: %s at (%d,%d)", elem_name, x, y)
                            self.adapter.click(x, y)
                            time.sleep(step_wait)
                            _rec(step_desc, "click", {"x": x, "y": y})
                        else:
                            logger.warning("Recipe element '%s' not found in layout", elem_name)

                    elif step_action == "type_message":
                        if msg_text:
                            logger.info("🎯 Recipe type: '%s'", msg_text[:30])
                            self.adapter.type_text(msg_text)
                            time.sleep(step_wait)
                            _rec(f"Typed message: '{msg_text[:30]}'", "type", {"text": msg_text})
                        else:
                            logger.warning("No message text found for type_message step")

                    elif step_action == "press_key":
                        key = recipe_step.get("key", "enter")
                        logger.info("🎯 Recipe press: %s", key)
                        self.adapter.press_key(key)
                        time.sleep(step_wait)
                        _rec(step_desc, "press", {"key": key})

                logger.info("✅ Pre-flight recipe '%s' completed", matched_recipe_name)
                return pre_steps

            # No recipe matched — vision loop will take over
            logger.info("No recipe matched, vision loop will handle the rest")
            return pre_steps


        # ════════════════════════════════════════════════════════════════════
        # INTENT 2: WEB SEARCH — "search YouTube for X", "google X"
        # ════════════════════════════════════════════════════════════════════
        for engine, url_tpl in self._SEARCH_ENGINES.items():
            patterns = [
                rf'(?:search|look up|find)\s+(?:on\s+)?{engine}\s+(?:for\s+)?["\'"]?(.+?)["\'"]?$',
                rf'{engine}\s+(?:search\s+for|for)\s+["\'"]?(.+?)["\'"]?$',
                rf'(?:open|go to)\s+{engine}.*?(?:search for|and search)\s+(.+?)$',
            ]
            for pat in patterns:
                m = _re.search(pat, goal_lc, _re.IGNORECASE)
                if m:
                    query = m.group(1).strip().strip('"\'')
                    search_url = url_tpl.format(urllib.parse.quote_plus(query))
                    logger.info("Pre-flight WEB_SEARCH: %s → %s", engine, search_url)

                    browser = "microsoft edge"  # default
                    for b in ["chrome", "firefox", "edge"]:
                        if b in goal_lc:
                            browser = self._APP_ALIASES.get(b, b)
                            break

                    _open_app(browser, wait=2.5)
                    _maximize()
                    # Navigate to URL via address bar
                    self.adapter.press_key("ctrl+l")
                    time.sleep(0.4)
                    self.adapter.type_text(search_url)
                    time.sleep(0.2)
                    self.adapter.press_key("enter")
                    time.sleep(2.0)
                    _rec(f"Navigated to {engine} search: {query}", "type", {"text": search_url})
                    return pre_steps

        # ════════════════════════════════════════════════════════════════════
        # INTENT 3: BROWSER URL — "open https://...", "go to X.com"
        # ════════════════════════════════════════════════════════════════════
        url_match = _re.search(
            r'(?:open|go to|navigate to|visit)\s+(https?://\S+|[\w\-]+\.\w{2,}(?:/\S*)?)',
            goal, _re.IGNORECASE
        )
        if url_match:
            raw_url = url_match.group(1).strip()
            if not raw_url.startswith("http"):
                raw_url = "https://" + raw_url
            logger.info("Pre-flight BROWSER_URL: %s", raw_url)

            browser = "microsoft edge"
            for b in ["chrome", "firefox", "edge"]:
                if b in goal_lc:
                    browser = self._APP_ALIASES.get(b, b)
                    break

            _open_app(browser, wait=2.5)
            _maximize()
            self.adapter.press_key("ctrl+l")
            time.sleep(0.4)
            self.adapter.type_text(raw_url)
            time.sleep(0.2)
            self.adapter.press_key("enter")
            time.sleep(2.0)
            _rec(f"Navigated to {raw_url}", "type", {"text": raw_url})
            return pre_steps

        # ════════════════════════════════════════════════════════════════════
        # INTENT 4: GENERIC APP — "open Spotify", "launch Calculator", etc.
        # ════════════════════════════════════════════════════════════════════
        app_match = _re.search(
            r'(?:open|launch|start|run)\s+([\w\s]+?)(?:\s+and|\s+then|\s*$)',
            goal, _re.IGNORECASE
        )
        if app_match:
            app_name = app_match.group(1).strip()
            # Skip if it's just a generic verb phrase (e.g. "open a file")
            _generic_words = {"a", "the", "my", "some", "file", "folder", "document", "app", "application"}
            if app_name.lower() not in _generic_words:
                logger.info("Pre-flight GENERIC_APP: '%s'", app_name)
                _open_app(app_name, wait=2.5)
                _maximize()
                return pre_steps

        # No known intent matched — return empty (vision loop handles everything)
        logger.info("Pre-flight: no intent matched, starting vision loop from scratch.")
        return pre_steps

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self, goal: str) -> VisionResult:
        """
        Run the vision-loop agent for the given goal.

        This is the main entry point — equivalent to what Claude does when
        you ask it to "use the computer."
        """
        logger.info("🚀 VisionAgent starting. Goal: %s", goal)
        result = VisionResult(goal=goal, success=False)

        # ── Initialize COM on this thread (required for pywinauto UIA) ─────
        # VisionAgent.run() is called via run_in_executor which spawns a new
        # thread pool thread where COM is NOT initialized.
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass  # non-fatal — UIA just won't work, OCR still will

        _no_change_count: int = 0  # consecutive actions with no screen change

        try:
            provider = self._get_provider()
            result.provider_used = provider.name
        except RuntimeError as e:
            result.error = str(e)
            logger.error("VisionAgent failed to get provider: %s", e)
            return result

        # ── Pre-flight: deterministic app setup before vision loop ──────────
        pre_steps = self._run_preflight(goal)
        steps: list[VisionStep] = list(pre_steps)  # include in trace
        # ───────────────────────────────────────────────────────────────────

        _consecutive_same: int = 0   # count of identical action+params repeats
        _last_action_sig: str = ""   # signature of last action for loop detection
        _last_screenshot_raw: str = ""  # raw screenshot (no grid) for change detection
        _screen_changed: bool = True    # did the screen change after last action?

        # ── Recall lessons from past runs ────────────────────────────────
        _detected_app = ""
        _MSG_APPS_RUN = ["whatsapp", "telegram", "signal", "teams", "slack", "discord"]
        _ALL_KNOWN_APPS = list(self._ui_layouts.keys()) if self._ui_layouts else []
        for _a in (_MSG_APPS_RUN + _ALL_KNOWN_APPS):
            if _a in goal.lower():
                _detected_app = _a
                break

        past_lessons = self._memory.recall(goal)
        if past_lessons:
            logger.info("📚 Recalled %d chars of lessons from past runs", len(past_lessons))

        for step_num in range(1, self.max_steps + 1):
            logger.info("👁️  Step %d/%d", step_num, self.max_steps)

            # 1. Capture screen — raw (for OCR + diff) and annotated (for LLM)
            try:
                screenshot_b64 = self._capture_screenshot_b64()  # annotated with grid
            except Exception as e:
                logger.error("Screenshot failed: %s", e)
                result.error = f"Screenshot failed: {e}"
                break

            # 1b. OCR: extract visible text from raw screen
            ocr_text = self._ocr_screen_text()
            if ocr_text:
                logger.info("📝 OCR: %d chars visible text extracted", len(ocr_text))

            # 2. Ask vision LLM what to do (with OCR context + change feedback)
            # 1c. Live UI elements via Windows Accessibility API (pywinauto)
            try:
                if self._uia and self._uia.available:
                    uia_context = self._uia.get_element_context()
                    if uia_context:
                        ocr_text = (ocr_text or "") + "\n" + uia_context
            except Exception as e:
                logger.debug("UIA element scan skipped (non-fatal): %s", e)
                self._uia = None  # disable for rest of this run

            # 1d. Inject known UI layout context (pre-trained element positions)
            layout_ctx = self._get_layout_context(goal)
            if layout_ctx:
                ocr_text = (ocr_text or "") + "\n" + layout_ctx

            # 1d. Inject lessons from past runs
            if past_lessons:
                ocr_text = (ocr_text or "") + "\n" + past_lessons


            screen_size = self._get_screen_size()
            try:
                decision = provider.decide(
                    screenshot_b64, goal, steps, screen_size,
                    ocr_text=ocr_text, screen_changed=_screen_changed
                )
            except json.JSONDecodeError as e:
                logger.error("Vision LLM returned invalid JSON: %s", e)
                # Try next provider
                self._provider = None
                try:
                    provider = self._get_provider()
                    result.provider_used = provider.name
                    decision = provider.decide(
                        screenshot_b64, goal, steps, screen_size,
                        ocr_text=ocr_text, screen_changed=_screen_changed
                    )
                except Exception as e2:
                    result.error = f"All providers failed: {e2}"
                    break
            except Exception as e:
                logger.error("Vision LLM call failed (step %d): %s", step_num, e)
                # If one provider fails, try to fall back
                current_provider_name = provider.name
                self._provider = None
                try:
                    provider = self._get_provider()
                    if provider.name == current_provider_name:
                        result.error = f"Provider failed and no fallback found: {e}"
                        break
                    logger.info("🔄 Failed over from %s to %s", current_provider_name, provider.name)
                    result.provider_used = provider.name
                    decision = provider.decide(
                        screenshot_b64, goal, steps, screen_size,
                        ocr_text=ocr_text, screen_changed=_screen_changed
                    )
                except Exception as e2:
                    result.error = f"All providers failed: {e2}"
                    break

            # ── Stuck-loop detection ────────────────────────────────────────────
            thought = decision.get("thought", "")
            action  = decision.get("action", "screenshot")
            params  = decision.get("params", {})
            is_done = decision.get("done", False) or action == "done"

            # Build signature — screenshots count too (no infinite "just observe" loops)
            action_sig = f"{action}:{sorted(params.items()) if params else ''}"
            if action_sig == _last_action_sig:
                _consecutive_same += 1
            else:
                _consecutive_same = 0
                _last_action_sig = action_sig

            STUCK_THRESHOLD = 2  # after N identical actions → escape

            # ── Screenshot throttle: NEVER allow 2 screenshots in a row ──────
            if action == "screenshot" and _last_action_sig.startswith("screenshot:"):
                logger.info("🚫 Blocking consecutive screenshot — forcing action")
                action = "screenshot"  # will be overridden below
                _consecutive_same = STUCK_THRESHOLD  # trigger escape immediately

            if _consecutive_same >= STUCK_THRESHOLD and action != "done":
                logger.warning(
                    "⚠️ Stuck on '%s' x%d — choosing escape strategy.",
                    action, _consecutive_same + 1
                )
                _consecutive_same = 0
                _last_action_sig = ""

                # ── Strategy A: screenshot loop → FORCE a concrete action ───────
                if action == "screenshot":
                    logger.info("🎯 Escape A: Forcing action (no more screenshots).")
                    hint = (
                        "STOP TAKING SCREENSHOTS. You MUST take a concrete action NOW. "
                        "Choose click_ui, click_text, click, type, or press. "
                        "Do NOT return screenshot. If you see UI elements listed, use click_ui. "
                        "If you see text on screen, use click_text. ACT NOW."
                    )
                    try:
                        screen_size2 = self._get_screen_size()
                        fresh_b64 = self._capture_screenshot_b64()
                        decision = provider.decide(
                            fresh_b64, goal, steps, screen_size2,
                            stuck_hint=hint, ocr_text=ocr_text,
                            screen_changed=_screen_changed
                        )
                        action  = decision.get("action", "screenshot")
                        params  = decision.get("params", {})
                        thought = decision.get("thought", "")
                        is_done = decision.get("done", False) or action == "done"

                        # If LLM STILL returns screenshot, force click_text on most prominent OCR text
                        if action == "screenshot":
                            logger.info("🚨 LLM refused to act — auto-clicking first OCR text")
                            if ocr_text:
                                # Pick first meaningful word from OCR
                                words = [w.strip() for w in ocr_text.split() if len(w.strip()) > 3]
                                if words:
                                    target_word = words[0]
                                    action = "click_text"
                                    params = {"text": target_word}
                                    thought = f"Forced action: clicking OCR text '{target_word}'"
                                else:
                                    action = "press"
                                    params = {"key": "tab"}
                                    thought = "Forced action: pressing Tab to move focus"
                            else:
                                action = "press"
                                params = {"key": "tab"}
                                thought = "Forced action: pressing Tab to move focus"

                        logger.info("🎯 Overridden action: %s %s", action, params)
                    except Exception as e_hint:
                        logger.warning("Hint-override failed: %s", e_hint)

                # ── Strategy B: click loop at bottom of screen ─────────────
                elif action == "click" and params.get("y", 0) > 900:
                    import re as _re
                    # Sub-case B1: agent is trying to click a SEND BUTTON → just press Enter
                    _send_keywords = ["send button", "send the message", "send icon",
                                      "click send", "send button is", "send button visible"]
                    _thought_lower = thought.lower()
                    _is_send_button = any(kw in _thought_lower for kw in _send_keywords)

                    if _is_send_button:
                        logger.info("✉️ Escape B1: Send button click stuck → pressing Enter to send.")
                        if self.adapter:
                            self.adapter.press_key("enter")
                            time.sleep(0.5)
                        step = VisionStep(
                            step_num=step_num,
                            thought="Stuck clicking send button. Pressed Enter to send message.",
                            action="press", params={"key": "enter"},
                            success=True, message="Pressed Enter to send.",
                        )
                        steps.append(step)
                        time.sleep(self.STEP_PAUSE)
                        continue

                    # Sub-case B2: taskbar / other bottom-area click → Windows Search
                    app_match = _re.search(
                        r'open\s+([\w\s]+?)(?:\s+and|\s+to|\s+app|$)',
                        goal, _re.IGNORECASE
                    )
                    app_name = app_match.group(1).strip() if app_match else "whatsapp"
                    logger.info("🔍 Escape B2: Windows Search for '%s'", app_name)
                    if self.adapter:
                        self.adapter.press_key("win")
                        time.sleep(0.8)
                        self.adapter.type_text(app_name)
                        time.sleep(1.5)
                        self.adapter.press_key("enter")
                        time.sleep(2.5)
                    step = VisionStep(
                        step_num=step_num,
                        thought=f"Escaping click loop: Windows Search for '{app_name}'.",
                        action="press", params={"key": "win"},
                        success=True, message="Windows Search escape.",
                    )
                    steps.append(step)
                    time.sleep(self.STEP_PAUSE)
                    continue

                # ── Strategy C: click loop inside app area → click msg box + type ──
                elif action == "click" and params.get("y", 0) <= 900:
                    import re as _re
                    # Extract the message the user wants to send from the goal
                    msg_match = _re.search(
                        r'(?:send|type|write|message)[:\s]+["\']?(.+?)["\']?$',
                        goal, _re.IGNORECASE
                    )
                    msg_text = msg_match.group(1).strip() if msg_match else "Hello!"
                    w, h = self._get_screen_size()
                    # Message input is always near the bottom center of the screen
                    input_x, input_y = w // 2, int(h * 0.93)
                    logger.info(
                        "✏️ Escape C: Directly clicking message input (%d,%d) and typing.",
                        input_x, input_y
                    )
                    if self.adapter:
                        self.adapter.click(input_x, input_y)
                        time.sleep(0.3)
                        self.adapter.type_text(msg_text)
                        time.sleep(0.3)
                        self.adapter.press_key("enter")
                    step = VisionStep(
                        step_num=step_num,
                        thought=f"Escaping click loop: typed message directly into input box.",
                        action="type", params={"text": msg_text},
                        success=True, message="Direct type escape.",
                    )
                    steps.append(step)
                    time.sleep(self.STEP_PAUSE)
                    continue

                # ── Strategy D: scroll or other repeated action ────────────────
                else:
                    import re as _re

                    # D1: stuck scrolling → use in-app search (Ctrl+F) to find the contact
                    if action == "scroll":
                        # Extract contact name from goal (e.g. "send a message to Shreyas")
                        contact_match = _re.search(
                            r'(?:to|for|with)\s+([\w\s]+?)(?:\s+and|\s+a\s+message|$)',
                            goal, _re.IGNORECASE
                        )
                        contact_name = contact_match.group(1).strip() if contact_match else ""
                        if not contact_name:
                            # Fallback: try to extract from "send ... to Name"
                            contact_match2 = _re.search(r'\bto\s+(\w+)', goal, _re.IGNORECASE)
                            contact_name = contact_match2.group(1).strip() if contact_match2 else "contact"

                        logger.info("🔎 Escape D1: In-app Ctrl+F search for '%s'", contact_name)
                        if self.adapter:
                            self.adapter.press_key("ctrl+f")   # Open in-app search
                            time.sleep(0.6)
                            self.adapter.type_text(contact_name)
                            time.sleep(1.2)                    # Wait for results to load
                            self.adapter.press_key("enter")    # Select top result
                            time.sleep(1.0)
                        step = VisionStep(
                            step_num=step_num,
                            thought=f"Stuck scrolling. Used Ctrl+F to search for '{contact_name}'.",
                            action="press", params={"key": "ctrl+f"},
                            success=True, message="In-app search escape.",
                        )
                        steps.append(step)
                        time.sleep(self.STEP_PAUSE)
                        continue

                    # D2: any other repeated action → Windows Search
                    app_match = _re.search(
                        r'open\s+([\w\s]+?)(?:\s+and|\s+to|\s+app|$)',
                        goal, _re.IGNORECASE
                    )
                    app_name = app_match.group(1).strip() if app_match else "whatsapp"
                    logger.info("🔍 Escape D2: Windows Search for '%s'", app_name)
                    if self.adapter:
                        self.adapter.press_key("win")
                        time.sleep(0.8)
                        self.adapter.type_text(app_name)
                        time.sleep(1.5)
                        self.adapter.press_key("enter")
                        time.sleep(2.5)
                    step = VisionStep(
                        step_num=step_num,
                        thought=f"General escape: Windows Search for '{app_name}'.",
                        action="press", params={"key": "win"},
                        success=True, message="Windows Search escape.",
                    )
                    steps.append(step)
                    time.sleep(self.STEP_PAUSE)
                    continue

            # ───────────────────────────────────────────────────────────────────

            logger.info("💭 Thought: %s", thought)
            logger.info("🎯 Action: %s %s", action, params)

            # 3. Execute action
            success, message = self._execute_action(action, params)

            # 3b. Take a post-action screenshot to detect if screen changed
            _screen_changed = True
            if action not in ("done", "screenshot"):
                time.sleep(0.5)  # brief pause for UI update
                try:
                    post_b64 = self._capture_screenshot_b64()
                    change_ratio = self._compare_screenshots(screenshot_b64, post_b64)
                    _screen_changed = change_ratio > 0.02  # >2% pixels changed
                    logger.info(
                        "📊 Screen change: %.1f%% %s",
                        change_ratio * 100,
                        "✔ changed" if _screen_changed else "✖ NO change"
                    )
                    if not _screen_changed:
                        _no_change_count += 1
                        message += " [WARNING: screen did not change]"
                        if _no_change_count >= 2:
                            ocr_text = (ocr_text or "") + (
                                f"\n\n\u26a0\ufe0f CRITICAL: Last {_no_change_count} actions had NO EFFECT. "
                                f"Coordinate clicks are WRONG. Use click_ui or click_text instead."
                            )
                    else:
                        _no_change_count = 0
                except Exception:
                    pass  # if comparison fails, assume it changed

            # 4. Record step
            step = VisionStep(
                step_num=step_num,
                thought=thought,
                action=action,
                params=params,
                success=success,
                message=message,
            )
            steps.append(step)

            # 5. Notify caller (e.g. for UI streaming)
            if self.on_step:
                try:
                    self.on_step(step)
                except Exception:
                    pass

            # 6. Check completion
            if is_done and success:
                logger.info("✅ Goal achieved in %d steps via %s", step_num, provider.name)
                result.success = True
                result.total_steps = step_num
                result.steps = steps
                # Learn from this successful run
                self._memory.learn(goal, steps, success=True, app=_detected_app)
                return result

            # 7. Pause between steps (let UI settle before next screenshot)
            time.sleep(self.STEP_PAUSE)

        # Loop ended without success
        result.steps = steps
        result.total_steps = len(steps)
        if not result.error:
            result.error = f"Reached max steps ({self.max_steps}) without completing goal."
        logger.warning("⚠️  VisionAgent ended: %s", result.error)
        # Learn from this failed run too
        self._memory.learn(goal, steps, success=False, app=_detected_app)
        return result

    # ------------------------------------------------------------------
    # Convenience factory
    # ------------------------------------------------------------------

    @classmethod
    def from_aria(cls, aria_core=None, **kwargs) -> "VisionAgent":
        """
        Build a VisionAgent using ARIA's existing adapter and vision manager.
        """
        adapter = None
        vision_manager = None

        if aria_core:
            if hasattr(aria_core, "executor"):
                executor = aria_core.executor
                if hasattr(executor, "adapter"):
                    adapter = executor.adapter
                if hasattr(executor, "vision"):
                    vision_manager = executor.vision

        return cls(adapter=adapter, vision_manager=vision_manager, **kwargs)
