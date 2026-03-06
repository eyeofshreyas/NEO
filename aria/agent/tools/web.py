"""
aria/agent/tools/web.py
Web search (DuckDuckGo / Brave / Tavily / Perplexity) + web fetch tools.
Ported from PicoClaw's pkg/tools/web.go (MIT License) – rewritten in Python.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
from urllib.parse import urlencode, urlparse, unquote

import requests

from .base import Tool, ToolResult

logger = logging.getLogger("aria.agent.tools.web")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Search providers
# ---------------------------------------------------------------------------

class _DuckDuckGoProvider:
    """Free, no-API-key DuckDuckGo HTML search."""
    MAX_RETRIES = 2

    def search(self, query: str, count: int) -> str:
        url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
                resp.raise_for_status()
                return self._extract(resp.text, count, query)
            except Exception as exc:  # noqa: BLE001
                if attempt == self.MAX_RETRIES:
                    raise
                logger.warning("DDG attempt %d failed: %s", attempt + 1, exc)
        return f"No results for: {query}"

    def _extract(self, html: str, count: int, query: str) -> str:
        link_re = re.compile(
            r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
            re.IGNORECASE,
        )
        snippet_re = re.compile(
            r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>',
            re.IGNORECASE,
        )
        links = link_re.findall(html)
        snippets = [m[0] for m in snippet_re.findall(html)]  # type: ignore[arg-type]

        if not links:
            return f"No results found for: {query}"

        lines = [f"Results for: {query} (via DuckDuckGo)"]
        for i, (href, title) in enumerate(links[:count]):
            title = _strip_tags(title).strip()
            href = _unwrap_ddg_url(href)
            lines.append(f"{i + 1}. {title}\n   {href}")
            if i < len(snippets):
                snip = _strip_tags(snippets[i]).strip()
                if snip:
                    lines.append(f"   {snip}")
        return "\n".join(lines)


class _BraveProvider:
    def __init__(self, api_key: str, max_results: int = 5) -> None:
        self.api_key = api_key
        self.max_results = max_results

    def search(self, query: str, count: int) -> str:
        url = f"https://api.search.brave.com/res/v1/web/search?q={requests.utils.quote(query)}&count={count}"
        resp = requests.get(
            url,
            headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("web", {}).get("results", [])
        if not results:
            return f"No results for: {query}"
        lines = [f"Results for: {query} (via Brave)"]
        for i, r in enumerate(results[:count]):
            lines.append(f"{i + 1}. {r.get('title', '')}\n   {r.get('url', '')}")
            if r.get("description"):
                lines.append(f"   {r['description']}")
        return "\n".join(lines)


class _TavilyProvider:
    def __init__(self, api_key: str, base_url: str = "") -> None:
        self.api_key = api_key
        self.base_url = base_url or "https://api.tavily.com/search"

    def search(self, query: str, count: int) -> str:
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "advanced",
            "include_answer": False,
            "include_images": False,
            "include_raw_content": False,
            "max_results": count,
        }
        resp = requests.post(self.base_url, json=payload, timeout=10)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            return f"No results for: {query}"
        lines = [f"Results for: {query} (via Tavily)"]
        for i, r in enumerate(results[:count]):
            lines.append(f"{i + 1}. {r.get('title', '')}\n   {r.get('url', '')}")
            if r.get("content"):
                lines.append(f"   {r['content'][:300]}")
        return "\n".join(lines)


class _PerplexityProvider:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def search(self, query: str, count: int) -> str:
        payload = {
            "model": "sonar",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a search assistant. Provide concise search results with "
                        "titles, URLs, and brief descriptions in the format:\n"
                        "1. Title\n   URL\n   Description\n\nDo not add extra commentary."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Search for: {query}. Provide up to {count} relevant results.",
                },
            ],
            "max_tokens": 1000,
        }
        resp = requests.post(
            "https://api.perplexity.ai/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT},
            timeout=30,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices", [])
        if not choices:
            return f"No results for: {query}"
        content = choices[0].get("message", {}).get("content", "")
        return f"Results for: {query} (via Perplexity)\n{content}"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class WebSearchTool(Tool):
    """Search the web for current information."""

    def __init__(
        self,
        brave_api_key: str = "",
        brave_enabled: bool = False,
        brave_max_results: int = 5,
        tavily_api_key: str = "",
        tavily_enabled: bool = False,
        tavily_max_results: int = 5,
        duckduckgo_enabled: bool = True,
        duckduckgo_max_results: int = 5,
        perplexity_api_key: str = "",
        perplexity_enabled: bool = False,
        perplexity_max_results: int = 5,
    ) -> None:
        # Priority: Perplexity > Brave > Tavily > DuckDuckGo
        if perplexity_enabled and perplexity_api_key:
            self._provider = _PerplexityProvider(perplexity_api_key)
            self._max_results = perplexity_max_results
        elif brave_enabled and brave_api_key:
            self._provider = _BraveProvider(brave_api_key, brave_max_results)
            self._max_results = brave_max_results
        elif tavily_enabled and tavily_api_key:
            self._provider = _TavilyProvider(tavily_api_key)
            self._max_results = tavily_max_results
        elif duckduckgo_enabled:
            self._provider = _DuckDuckGoProvider()
            self._max_results = duckduckgo_max_results
        else:
            self._provider = None  # type: ignore[assignment]
            self._max_results = 5

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for current information. "
            "Returns titles, URLs, and snippets from search results."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"},
                "count": {
                    "type": "integer",
                    "description": "Number of results (1-10)",
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        if self._provider is None:
            return ToolResult.error("No web search provider configured. Set BRAVE_API_KEY, TAVILY_API_KEY, or enable DuckDuckGo.")
        query = args.get("query", "").strip()
        if not query:
            return ToolResult.error("query is required")
        count = int(args.get("count", self._max_results))
        count = max(1, min(count, 10))
        try:
            result = self._provider.search(query, count)
            return ToolResult.ok(result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Web search failed")
            return ToolResult.error(f"Search failed: {exc}")


class WebFetchTool(Tool):
    """Fetch a URL and extract readable text content."""

    def __init__(self, max_chars: int = 50_000) -> None:
        self.max_chars = max(100, max_chars)

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return (
            "Fetch a URL and extract readable content (HTML → text). "
            "Use this to get weather info, news, articles, or any web content."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to fetch"},
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to extract",
                    "minimum": 100,
                },
            },
            "required": ["url"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        url = args.get("url", "").strip()
        if not url:
            return ToolResult.error("url is required")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolResult.error("Only http/https URLs are allowed")
        if not parsed.netloc:
            return ToolResult.error("Missing domain in URL")
        max_chars = int(args.get("max_chars", self.max_chars))
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=60,
                allow_redirects=True,
            )
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            if "application/json" in content_type:
                try:
                    text = json.dumps(resp.json(), indent=2)
                    extractor = "json"
                except Exception:
                    text = resp.text
                    extractor = "raw"
            elif "text/html" in content_type or resp.text.lstrip().startswith(("<!", "<html")):
                text = _extract_html_text(resp.text)
                extractor = "text"
            else:
                text = resp.text
                extractor = "raw"

            truncated = len(text) > max_chars
            if truncated:
                text = text[:max_chars]

            summary = (
                f"Fetched {len(text)} chars from {url} "
                f"(extractor={extractor}, truncated={truncated})\n\n{text}"
            )
            return ToolResult.ok(summary)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Web fetch failed for %s", url)
            return ToolResult.error(f"Fetch failed: {exc}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_tags(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html)


def _unwrap_ddg_url(href: str) -> str:
    """Extract actual URL from DuckDuckGo redirect URLs."""
    if "uddg=" in href:
        decoded = unquote(href)
        idx = decoded.find("uddg=")
        if idx != -1:
            return decoded[idx + 5:]
    return href


def _extract_html_text(html: str) -> str:
    """Strip scripts, styles, and tags; collapse whitespace."""
    html = re.sub(r"<script[\s\S]*?</script>", "", html, flags=re.IGNORECASE)
    html = re.sub(r"<style[\s\S]*?</style>", "", html, flags=re.IGNORECASE)
    html = re.sub(r"<[^>]+>", "", html)
    html = re.sub(r"[^\S\n]+", " ", html)
    html = re.sub(r"\n{3,}", "\n\n", html)
    lines = [line.strip() for line in html.splitlines() if line.strip()]
    return "\n".join(lines)


def web_search_tool_from_env() -> WebSearchTool:
    """Construct a WebSearchTool from environment variables."""
    return WebSearchTool(
        brave_api_key=os.getenv("BRAVE_API_KEY", ""),
        brave_enabled=bool(os.getenv("BRAVE_API_KEY")),
        brave_max_results=int(os.getenv("BRAVE_MAX_RESULTS", "5")),
        tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
        tavily_enabled=bool(os.getenv("TAVILY_API_KEY")),
        tavily_max_results=int(os.getenv("TAVILY_MAX_RESULTS", "5")),
        duckduckgo_enabled=os.getenv("DUCKDUCKGO_ENABLED", "true").lower() != "false",
        duckduckgo_max_results=int(os.getenv("DUCKDUCKGO_MAX_RESULTS", "5")),
        perplexity_api_key=os.getenv("PERPLEXITY_API_KEY", ""),
        perplexity_enabled=bool(os.getenv("PERPLEXITY_API_KEY")),
        perplexity_max_results=int(os.getenv("PERPLEXITY_MAX_RESULTS", "5")),
    )
