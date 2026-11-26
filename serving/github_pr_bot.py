"""CLI bot that proposes a sandbox-verified unified diff for a target Python file."""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path

from patchforge.model_adapter import load_generator
from serving.app import PatchService


def format_pr_comment(
    file_path: Path,
    buggy_code: str,
    result: dict[str, object],
) -> str:
    """Render a unified diff PR comment annotated with sandbox verification status."""
    fixed_code = str(result["fixed_code"])
    diff_lines = list(
        difflib.unified_diff(
            buggy_code.splitlines(keepends=True),
            fixed_code.splitlines(keepends=True),
            fromfile=f"a/{file_path.as_posix()}",
            tofile=f"b/{file_path.as_posix()}",
        )
    )
    diff_block = "".join(diff_lines) or "(No diff generated)"
    status = "VERIFIED IN SANDBOX" if result["verified"] else f"UNVERIFIED ({result['error']})"
    return (
        f"### PatchForge Automated Fix Proposal\n\n"
        f"- **Backend:** `{result['backend']}`\n"
        f"- **Status:** {status}\n"
        f"- **Latency:** `{result['latency_ms']} ms`\n\n"
        f"```diff\n{diff_block}\n```\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a sandbox-verified PR diff comment.")
    parser.add_argument("--file", type=Path, required=True, help="Path to buggy Python file")
    parser.add_argument("--issue", type=str, required=True, help="Bug description")
    parser.add_argument("--tests", type=Path, required=False, help="Optional test script path")
    parser.add_argument("--backend", type=str, default="baseline")
    args = parser.parse_args()

    buggy_code = args.file.read_text(encoding="utf-8")
    test_code = args.tests.read_text(encoding="utf-8") if args.tests else ""
    service = PatchService(load_generator(args.backend))
    result = service.patch(buggy_code, args.issue, test_code)
    print(format_pr_comment(args.file, buggy_code, result))


if __name__ == "__main__":
    main()
