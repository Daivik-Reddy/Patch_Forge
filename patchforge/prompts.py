"""Shared prompt formatting helpers used consistently across training, eval, and serving."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are PatchForge, an automated Python bug-repair model. "
    "Given buggy Python code and a failing test or issue description, "
    "return ONLY the corrected Python code with no markdown fences or commentary."
)


def format_repair_prompt(buggy_code: str, issue_description: str, test_code: str = "") -> str:
    """Build a deterministic instruction prompt for bug-repair tasks."""
    parts = [
        f"### System\n{SYSTEM_PROMPT}",
        f"### Issue\n{issue_description.strip()}",
        f"### Buggy Code\n{buggy_code.strip()}",
    ]
    if test_code.strip():
        parts.append(f"### Failing Test\n{test_code.strip()}")
    parts.append("### Fixed Code\n")
    return "\n\n".join(parts)


def strip_code_fences(text: str) -> str:
    """Remove accidental markdown code fences from model output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned
