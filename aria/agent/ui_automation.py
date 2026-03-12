"""
aria/agent/ui_automation.py

Windows UI Automation wrapper using pywinauto.

Provides EXACT UI element detection via the Windows Accessibility API (UIA).
No OCR, no vision model — the OS tells us exactly what's on screen:
  - Button positions, labels, states
  - Text field locations and content
  - Menu items, list items, checkboxes
  - Any element with an accessibility name

This is the most reliable way to interact with Windows apps.
Falls back gracefully if pywinauto is not available.

NOTE: pywinauto is imported LAZILY (not at module level) because it
requires COM initialization on the calling thread first.
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("aria.agent.ui_automation")

# ─── Global state ──────────────────────────────────────────────────────
_pywinauto_available: Optional[bool] = None  # None = not checked yet
_com_initialized = False


def _ensure_com():
    """Initialize COM on the current thread. Must be called BEFORE importing pywinauto."""
    global _com_initialized
    if _com_initialized:
        return
    try:
        import pythoncom
        pythoncom.CoInitialize()
        _com_initialized = True
        logger.debug("COM initialized via pythoncom")
    except ImportError:
        try:
            import comtypes
            comtypes.CoInitialize()
            _com_initialized = True
            logger.debug("COM initialized via comtypes")
        except Exception:
            pass
    except OSError:
        # Already initialized (S_FALSE / RPC_E_CHANGED_MODE) — that's fine
        _com_initialized = True


def _check_pywinauto() -> bool:
    """Check if pywinauto is available (lazy check, done once)."""
    global _pywinauto_available
    if _pywinauto_available is not None:
        return _pywinauto_available

    # Ensure COM is ready BEFORE importing pywinauto
    _ensure_com()

    # Set coinit_flags before pywinauto import
    if not hasattr(sys, 'coinit_flags'):
        sys.coinit_flags = 2  # COINIT_APARTMENTTHREADED

    try:
        import pywinauto  # noqa: F401
        _pywinauto_available = True
        logger.info("✅ pywinauto available — UI Automation enabled")
    except ImportError:
        _pywinauto_available = False
        logger.info("pywinauto not installed — UI Automation disabled")

    return _pywinauto_available


@dataclass
class UIElement:
    """A detected UI element from the accessibility tree."""
    name: str               # element text/label
    control_type: str       # Button, Edit, ListItem, etc.
    x: int                  # center X pixel
    y: int                  # center Y pixel
    width: int
    height: int
    enabled: bool
    automaton_id: str = ""  # unique automation ID if available


class UIAutomation:
    """
    Wrapper around pywinauto for UI element detection and interaction.

    Usage:
        uia = UIAutomation()

        # Get all clickable elements in the foreground window
        elements = uia.get_elements()

        # Click an element by name
        uia.click_by_name("Send")

        # Get element tree as text (for LLM prompt injection)
        context = uia.get_element_context()
    """

    def __init__(self):
        self._app = None  # pywinauto Application (set lazily)
        self._last_window_title: str = ""
        self._element_cache: list[UIElement] = []
        self._cache_time: float = 0

    @property
    def available(self) -> bool:
        return _check_pywinauto()

    # ------------------------------------------------------------------
    # Window connection
    # ------------------------------------------------------------------

    def _connect_foreground(self) -> bool:
        """Connect to the currently active (foreground) window."""
        if not _check_pywinauto():
            return False
        _ensure_com()
        try:
            from pywinauto import Application
            app = Application(backend="uia").connect(active_only=True)
            self._app = app
            try:
                self._last_window_title = app.top_window().window_text()
            except Exception:
                self._last_window_title = "Unknown"
            return True
        except Exception as e:
            logger.debug("Could not connect to foreground window: %s", e)
            return False

    def connect_to_app(self, title_pattern: str) -> bool:
        """Connect to a specific app window by title pattern."""
        if not _check_pywinauto():
            return False
        _ensure_com()
        try:
            from pywinauto import Application
            app = Application(backend="uia").connect(
                title_re=f".*{title_pattern}.*",
                timeout=3
            )
            self._app = app
            self._last_window_title = app.top_window().window_text()
            logger.info("🔗 Connected to: %s", self._last_window_title)
            return True
        except Exception as e:
            logger.debug("Could not connect to '%s': %s", title_pattern, e)
            return False

    # ------------------------------------------------------------------
    # Element discovery
    # ------------------------------------------------------------------

    def get_elements(self, max_depth: int = 4, max_elements: int = 50,
                     use_cache: bool = True) -> list[UIElement]:
        """
        Get all interactive UI elements from the current window.

        Args:
            max_depth: how deep to traverse the element tree
            max_elements: cap on elements to avoid huge trees
            use_cache: reuse recent results (within 2s)

        Returns:
            List of UIElement with positions and labels.
        """
        if not _check_pywinauto():
            return []

        _ensure_com()

        # Return cached if fresh enough
        if use_cache and self._element_cache and (time.time() - self._cache_time) < 2.0:
            return self._element_cache

        # Connect to foreground if not connected
        if not self._app:
            if not self._connect_foreground():
                return []

        elements: list[UIElement] = []

        try:
            window = self._app.top_window()
            wrapper = window.wrapper_object()

            # Relevant control types we care about
            _INTERACTIVE_TYPES = {
                "Button", "Edit", "ComboBox", "CheckBox", "RadioButton",
                "MenuItem", "ListItem", "TabItem", "Hyperlink",
                "Text", "Image", "Group", "ToolBar", "TreeItem",
            }

            def _walk(element, depth=0):
                if depth > max_depth or len(elements) >= max_elements:
                    return
                try:
                    ctrl_type = element.element_info.control_type or ""
                    name = element.element_info.name or ""

                    if name.strip() and ctrl_type in _INTERACTIVE_TYPES:
                        rect = element.rectangle()
                        w = rect.width()
                        h = rect.height()
                        if w > 5 and h > 5 and rect.left >= 0 and rect.top >= 0:
                            cx = rect.left + w // 2
                            cy = rect.top + h // 2
                            elements.append(UIElement(
                                name=name.strip()[:60],
                                control_type=ctrl_type,
                                x=cx, y=cy,
                                width=w, height=h,
                                enabled=element.is_enabled(),
                                automaton_id=element.element_info.automation_id or "",
                            ))
                except Exception:
                    pass

                try:
                    for child in element.children():
                        if len(elements) >= max_elements:
                            break
                        _walk(child, depth + 1)
                except Exception:
                    pass

            _walk(wrapper)

        except Exception as e:
            logger.debug("Element tree walk failed: %s", e)
            self._app = None
            return []

        self._element_cache = elements
        self._cache_time = time.time()

        logger.info(
            "🔍 Found %d UI elements in '%s'",
            len(elements), self._last_window_title
        )
        return elements

    # ------------------------------------------------------------------
    # Element interaction
    # ------------------------------------------------------------------

    def click_by_name(self, name: str, control_type: str = None) -> tuple[bool, str]:
        """
        Find and click an element by its accessibility name.

        Args:
            name: text/label of the element to click
            control_type: optional filter (e.g., "Button", "Edit")

        Returns:
            (success, message)
        """
        elements = self.get_elements(use_cache=False)

        target = None
        name_lc = name.lower()

        # Exact match first
        for elem in elements:
            if elem.name.lower() == name_lc:
                if control_type is None or elem.control_type == control_type:
                    target = elem
                    break

        # Partial match fallback
        if not target:
            for elem in elements:
                if name_lc in elem.name.lower():
                    if control_type is None or elem.control_type == control_type:
                        target = elem
                        break

        if target:
            logger.info(
                "⚡ UIA click: '%s' (%s) at (%d, %d)",
                target.name, target.control_type, target.x, target.y
            )
            try:
                import pyautogui
                pyautogui.click(target.x, target.y)
                return True, (
                    f"UIA click: '{target.name}' ({target.control_type}) "
                    f"at ({target.x},{target.y}) — exact position from accessibility API"
                )
            except Exception as e:
                return False, f"UIA click failed: {e}"

        available = ", ".join(f"'{e.name}'({e.control_type})" for e in elements[:10])
        return False, f"Element '{name}' not found via UIA. Available: {available}"

    # ------------------------------------------------------------------
    # Context for LLM prompt
    # ------------------------------------------------------------------

    def get_element_context(self, max_items: int = 25) -> str:
        """
        Get a formatted list of visible UI elements for LLM prompt injection.
        Returns a string describing all interactive elements with their positions.
        """
        elements = self.get_elements()
        if not elements:
            return ""

        lines = [
            f"\n== LIVE UI ELEMENTS (from Windows Accessibility API) ==",
            f"Window: {self._last_window_title}",
            f"Use click_ui {{\"name\": \"<element_name>\"}} to click these (100% accurate):",
        ]

        for elem in elements[:max_items]:
            status = "✓" if elem.enabled else "✗disabled"
            lines.append(
                f"  [{elem.control_type}] \"{elem.name}\" at ({elem.x},{elem.y}) {status}"
            )

        if len(elements) > max_items:
            lines.append(f"  ... and {len(elements) - max_items} more elements")

        return "\n".join(lines)

    def get_element_names(self) -> list[str]:
        """Return just the names of all detected elements."""
        return [e.name for e in self.get_elements()]
