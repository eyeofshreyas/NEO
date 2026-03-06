"""
aria/agent/tools/vision.py
Vision / image analysis tool using ARIA's existing brain or OpenAI vision API.
The tool accepts a file path or URL to an image and returns a description.
"""
from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .base import Tool, ToolResult

logger = logging.getLogger("aria.agent.tools.vision")


def _image_to_data_url(source: str) -> tuple[str | None, str | None]:
    """Load image from file path or URL and return (data_url, error)."""
    parsed = urlparse(source)
    is_url = parsed.scheme in ("http", "https")

    if is_url:
        try:
            resp = requests.get(source, timeout=30)
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "image/jpeg")
            b64 = base64.b64encode(resp.content).decode()
            return f"data:{content_type};base64,{b64}", None
        except Exception as exc:
            return None, f"Failed to download image: {exc}"
    else:
        p = Path(source)
        if not p.exists():
            return None, f"File not found: {source}"
        suffix = p.suffix.lower()
        mime_map = {
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".gif": "image/gif",
            ".webp": "image/webp",
        }
        content_type = mime_map.get(suffix, "image/jpeg")
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f"data:{content_type};base64,{b64}", None


class AnalyzeImageTool(Tool):
    """Analyze an image file or URL and describe its contents using a vision model."""

    def __init__(self, api_key: str = "", model: str = "gpt-4o") -> None:
        self._api_key = api_key or os.getenv("OPEN_AI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        self._model = model

    @property
    def name(self) -> str:
        return "analyze_image"

    @property
    def description(self) -> str:
        return (
            "Analyze a local image file or image URL using a vision model. "
            "Returns a detailed description of what's in the image."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Local file path or URL of the image to analyze",
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional instruction for what to focus on in the image",
                },
            },
            "required": ["source"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        source = str(args.get("source", "")).strip()
        if not source:
            return ToolResult.error("source (file path or URL) is required")

        prompt = str(args.get("prompt", "Describe this image in detail."))

        data_url, err = _image_to_data_url(source)
        if err:
            return ToolResult.error(err)

        if not self._api_key:
            return ToolResult.error("No OpenAI API key set for vision analysis (OPEN_AI_API_KEY)")

        try:
            from openai import OpenAI  # type: ignore[import]
            client = OpenAI(api_key=self._api_key)
            response = client.chat.completions.create(
                model=self._model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                max_tokens=1024,
            )
            description = response.choices[0].message.content or ""
            return ToolResult.ok(description)
        except Exception as exc:
            logger.exception("Vision analysis failed")
            return ToolResult.error(f"Vision analysis failed: {exc}")
