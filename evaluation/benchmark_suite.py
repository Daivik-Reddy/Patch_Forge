"""Automated evaluation suite and CI regression gate for PatchForge."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from evaluation.sandbox_runner import verify_patch
from patchforge.model_adapter import PatchGenerator, load_generator


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated benchmark metrics over the held-out golden set."""

    backend: str
    total_cases: int
    ast_valid_count: int
    passed_count: int
    ast_valid_rate: float
    pass_at_1: float
    p50_latency_ms: float
    p95_latency_ms: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile on a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round((pct / 100.0) * (len(sorted_values) - 1)))))
    return round(sorted_values[idx], 2)


def run_benchmark(
    golden_path: Path,
    generator: PatchGenerator,
    timeout_seconds: float = 3.0,
) -> tuple[EvalSummary, list[dict[str, object]]]:
    """Run generator + sandbox verification across all golden test cases."""
    cases = [
        json.loads(line)
        for line in golden_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise ValueError(f"Golden set is empty: {golden_path}")

    details: list[dict[str, object]] = []
    latencies: list[float] = []
    ast_valid_count = 0
    passed_count = 0

    for case in cases:
        t0 = time.perf_counter()
        candidate = generator.generate_fix(
            buggy_code=case["buggy_code"],
            issue_description=case["issue_description"],
            test_code=case["test_code"],
            reference_fix=case.get("reference_fix", ""),
        )
        gen_ms = (time.perf_counter() - t0) * 1000.0
        sbx = verify_patch(candidate, case["test_code"], timeout_seconds=timeout_seconds)
        total_ms = round(gen_ms + sbx.latency_ms, 2)
        latencies.append(total_ms)

        if sbx.ast_valid:
            ast_valid_count += 1
        if sbx.passed:
            passed_count += 1

        details.append(
            {
                "id": case["id"],
                "category": case.get("category", "unknown"),
                "ast_valid": sbx.ast_valid,
                "passed": sbx.passed,
                "latency_ms": total_ms,
                "error": sbx.error,
            }
        )

    latencies.sort()
    total = len(cases)
    summary = EvalSummary(
        backend=generator.name,
        total_cases=total,
        ast_valid_count=ast_valid_count,
        passed_count=passed_count,
        ast_valid_rate=round(ast_valid_count / total, 4),
        pass_at_1=round(passed_count / total, 4),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
    )
    return summary, details


def render_markdown_report(summary: EvalSummary, details: list[dict[str, object]]) -> str:
    """Format evaluation metrics as a GitHub PR comment / step summary table."""
    lines = [
        "## PatchForge Automated Evaluation Report",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Backend** | `{summary.backend}` |",
        f"| **Golden Cases** | {summary.total_cases} |",
        f"| **AST Validity** | {summary.ast_valid_rate * 100:.1f}% ({summary.ast_valid_count}/{summary.total_cases}) |",
        f"| **Sandbox Pass@1** | {summary.pass_at_1 * 100:.1f}% ({summary.passed_count}/{summary.total_cases}) |",
        f"| **p50 Latency** | {summary.p50_latency_ms:.2f} ms |",
        f"| **p95 Latency** | {summary.p95_latency_ms:.2f} ms |",
        "",
        "### Per-Case Breakdown",
        "| Case ID | Category | AST | Sandbox | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | ---: |",
    ]
    for item in details:
        ast_icon = "PASS" if item["ast_valid"] else "FAIL"
        sbx_icon = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| `{item['id']}` | `{item['category']}` | {ast_icon} | {sbx_icon} | {item['latency_ms']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PatchForge evaluation suite.")
    parser.add_argument("--golden", type=Path, default=Path("data/golden_set.jsonl"))
    parser.add_argument("--backend", type=str, default="baseline", help="baseline | oracle | hf:<dir>")
    parser.add_argument("--json-out", type=Path, default=Path("eval_report.json"))
    parser.add_argument("--md-out", type=Path, default=Path("eval_report.md"))
    parser.add_argument("--min-pass-at-1", type=float, default=0.0)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()

    generator = load_generator(args.backend)
    summary, details = run_benchmark(args.golden, generator)

    payload = {"summary": asdict(summary), "details": details}
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = render_markdown_report(summary, details)
    args.md_out.write_text(md_text, encoding="utf-8")
    print(md_text)

    if args.fail_on_regression and summary.pass_at_1 < args.min_pass_at_1:
        print(
            f"REGRESSION GATE FAILED: pass_at_1={summary.pass_at_1:.4f} < {args.min_pass_at_1:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
