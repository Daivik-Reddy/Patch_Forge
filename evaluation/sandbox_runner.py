"""Isolated subprocess sandbox for verifying candidate Python bug fixes."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of syntax-checking and executing a candidate patch against tests."""

    ast_valid: bool
    passed: bool
    timed_out: bool
    latency_ms: float
    error: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def is_valid_python(code: str) -> bool:
    """Return True if the candidate snippet parses cleanly as Python AST."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def verify_patch(
    candidate_code: str,
    test_code: str,
    timeout_seconds: float = 3.0,
) -> SandboxResult:
    """Execute candidate_code + test_code in an isolated temporary Python process."""
    start = time.perf_counter()
    if not is_valid_python(candidate_code):
        elapsed = (time.perf_counter() - start) * 1000.0
        return SandboxResult(
            ast_valid=False,
            passed=False,
            timed_out=False,
            latency_ms=round(elapsed, 2),
            error="SyntaxError: candidate patch is not valid Python",
        )

    combined_script = f"{candidate_code.rstrip()}\n\n{test_code.lstrip()}\n"
    with tempfile.TemporaryDirectory(prefix="patchforge_sbx_") as tmpdir:
        script_path = Path(tmpdir) / "verify_target.py"
        script_path.write_text(combined_script, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            elapsed = (time.perf_counter() - start) * 1000.0
            if proc.returncode == 0:
                return SandboxResult(
                    ast_valid=True,
                    passed=True,
                    timed_out=False,
                    latency_ms=round(elapsed, 2),
                )
            err = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()
            return SandboxResult(
                ast_valid=True,
                passed=False,
                timed_out=False,
                latency_ms=round(elapsed, 2),
                error=err[-500:],
            )
        except subprocess.TimeoutExpired:
            elapsed = (time.perf_counter() - start) * 1000.0
            return SandboxResult(
                ast_valid=True,
                passed=False,
                timed_out=True,
                latency_ms=round(elapsed, 2),
                error=f"TimeoutExpired after {timeout_seconds}s",
            )
