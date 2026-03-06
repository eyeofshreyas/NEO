"""
aria/agent/skills.py
Skills system: reads workspace/skills/*.md and injects them as additional
system prompt content — teaching the agent new, domain-specific behaviors.
Each skill file is a markdown document that the context builder loads.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("aria.agent.skills")


class SkillsManager:
    """Loads plain-markdown skill files from workspace/skills/ and
    exposes their combined content for injection into the system prompt.

    Skill file format (workspace/skills/coding.md):

        # Coding Assistant Mode
        When asked to write code, always include type hints and docstrings.
        Prefer functional approaches over mutating global state.
        ...

    Skills are loaded lazily and cached.
    Use `reload()` to hot-reload without restarting ARIA.
    """

    def __init__(self, workspace: str) -> None:
        self._skills_dir = Path(workspace) / "skills"
        self._skills_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, str] = {}

    def list_skills(self) -> list[str]:
        """Return a list of skill names (filenames without extension)."""
        return [f.stem for f in sorted(self._skills_dir.glob("*.md"))]

    def load_skill(self, name: str) -> str:
        """Load a specific skill by name. Returns '' if not found."""
        path = self._skills_dir / f"{name}.md"
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to load skill %r: %s", name, exc)
            return ""

    def get_all_skills_content(self, names: list[str] | None = None) -> str:
        """Return the combined content of all (or selected) skills.

        Args:
            names: If provided, only load these skills.
                   If None, load all skills in workspace/skills/.
        """
        skill_names = names if names is not None else self.list_skills()
        if not skill_names:
            return ""
        parts: list[str] = []
        for name in skill_names:
            if name not in self._cache:
                self._cache[name] = self.load_skill(name)
            content = self._cache[name]
            if content:
                parts.append(content.strip())
        if not parts:
            return ""
        return "\n\n---\n\n".join(parts)

    def reload(self) -> None:
        """Clear the cache so skills are re-read from disk on next access."""
        self._cache.clear()
        logger.info("Skills cache cleared — %d skill(s) available", len(self.list_skills()))

    def save_skill(self, name: str, content: str) -> None:
        """Write or overwrite a skill file."""
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        path = self._skills_dir / f"{safe_name}.md"
        path.write_text(content, encoding="utf-8")
        self._cache.pop(safe_name, None)
        logger.info("Saved skill %r (%d chars)", safe_name, len(content))
