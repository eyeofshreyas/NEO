
import logging
import asyncio
import base64
from typing import Optional, List, Dict, Any
from playwright.async_api import async_playwright, Page, Browser, BrowserContext

logger = logging.getLogger(__name__)

class BrowserManager:
    """
    Manages browser interactions using Playwright.
    """
    def __init__(self, headless: bool = False):
        self.headless = headless
        self.playwright = None
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self._lock = asyncio.Lock()

    async def start(self):
        """Starts the Playwright browser session."""
        async with self._lock:
            if self.page:
                return

            logger.info("Starting Playwright Browser...")
            self.playwright = await async_playwright().start()
            self.browser = await self.playwright.chromium.launch(headless=self.headless)
            self.context = await self.browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            )
            self.page = await self.context.new_page()
            logger.info("Browser started.")

    async def close(self):
        """Closes the browser session."""
        async with self._lock:
            if self.page:
                await self.page.close()
            if self.context:
                await self.context.close()
            if self.browser:
                await self.browser.close()
            if self.playwright:
                await self.playwright.stop()
            
            self.page = None
            self.context = None
            self.browser = None
            self.playwright = None
            logger.info("Browser closed.")

    async def navigate(self, url: str) -> bool:
        """Navigates to a URL."""
        if not self.page:
            await self.start()
        
        try:
            logger.info(f"Navigating to {url}")
            await self.page.goto(url, wait_until="domcontentloaded", timeout=15000)
            return True
        except Exception as e:
            logger.error(f"Failed to navigate to {url}: {e}")
            return False

    async def get_page_text(self) -> str:
        """Returns the visible text of the page."""
        if not self.page:
            return ""
        try:
            # Simple text extraction for now
            return await self.page.evaluate("document.body.innerText")
        except Exception as e:
            logger.error(f"Failed to get page text: {e}")
            return ""

    async def click_element(self, text: str) -> bool:
        """Clicks an element by text or selector."""
        if not self.page:
            return False
        
        try:
            logger.info(f"Clicking element with text: {text}")
            # Try efficient Locators first
            # 1. Exact text match
            locator = self.page.get_by_text(text, exact=True)
            if await locator.count() > 0:
                await locator.first.click()
                return True
            
            # 2. Contains text
            locator = self.page.get_by_text(text, exact=False)
            if await locator.count() > 0:
                await locator.first.click()
                return True
            
            # 3. Accessibility Role (Button/Link)
            locator = self.page.get_by_role("button", name=text)
            if await locator.count() > 0:
                await locator.first.click()
                return True
                
            locator = self.page.get_by_role("link", name=text)
            if await locator.count() > 0:
                await locator.first.click()
                return True

            logger.warning(f"Could not find clickable element for '{text}'")
            return False
            
        except Exception as e:
            logger.error(f"Failed to click '{text}': {e}")
            return False

    async def type_text(self, text_to_type: str, selector: str = None) -> bool:
        """
        Types text. If selector is provided, types there. 
        Otherwise tries to type in the currently focused element.
        """
        if not self.page:
            return False
            
        try:
            logger.info(f"Typing '{text_to_type}' (selector={selector})")
            if selector:
                await self.page.fill(selector, text_to_type)
            else:
                # Type into focused element
                await self.page.keyboard.type(text_to_type)
            return True
        except Exception as e:
            logger.error(f"Failed to type text: {e}")
            return False

    async def scroll(self, direction: str = "down", amount: int = 500) -> bool:
        """Scrolls the page."""
        if not self.page:
            return False
            
        try:
            if direction == "down":
                await self.page.mouse.wheel(0, amount)
            elif direction == "up":
                await self.page.mouse.wheel(0, -amount)
            await asyncio.sleep(0.5) # Let scroll settle
            return True
        except Exception as e:
            logger.error(f"Failed to scroll: {e}")
            return False

    async def capture_screenshot(self) -> Optional[str]:
        """Captures a screenshot of the current page and returns as base64 string."""
        if not self.page:
            return None
            
        try:
            logger.info("Capturing browser screenshot...")
            # Capture as bytes
            screenshot_bytes = await self.page.screenshot(type='jpeg', quality=80) 
            # Convert to base64
            b64_str = base64.b64encode(screenshot_bytes).decode('utf-8')
            return b64_str
        except Exception as e:
            logger.error(f"Failed to capture screenshot: {e}")
            return None
