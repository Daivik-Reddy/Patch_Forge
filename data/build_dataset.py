"""Dataset curation pipeline with SHA-256 deduplication and train/eval contamination guard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from patchforge.prompts import format_repair_prompt


def _normalize_code_hash(code: str) -> str:
    """Compute a whitespace-normalized SHA-256 hash to detect near-identical snippets."""
    normalized = "".join(code.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records, ignoring blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write records to newline-delimited JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f"{payload}\n" if payload else "", encoding="utf-8")


def build_datasets(
    raw_path: Path,
    golden_path: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Build leakage-free SFT and DPO training splits from raw bug-fix samples."""
    golden_records = _load_jsonl(golden_path)
    raw_records = _load_jsonl(raw_path)

    blocked_repos = {r["repo"] for r in golden_records if "repo" in r}
    blocked_hashes = {
        _normalize_code_hash(r["buggy_code"])
        for r in golden_records
        if "buggy_code" in r
    }

    seen_hashes: set[str] = set()
    sft_rows: list[dict[str, str]] = []
    dpo_rows: list[dict[str, str]] = []
    skipped_contaminated = 0
    skipped_duplicates = 0

    for row in raw_records:
        repo = row.get("repo", "")
        code_hash = _normalize_code_hash(row["buggy_code"])

        # Enforce strict repo-level and content-hash separation from golden evaluation set.
        if repo in blocked_repos or code_hash in blocked_hashes:
            skipped_contaminated += 1
            continue

        if code_hash in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(code_hash)

        prompt = format_repair_prompt(
            buggy_code=row["buggy_code"],
            issue_description=row["issue_description"],
            test_code=row.get("test_code", ""),
        )
        sft_rows.append({"id": row["id"], "prompt": prompt, "completion": row["chosen"]})
        if row.get("rejected"):
            dpo_rows.append(
                {
                    "id": row["id"],
                    "prompt": prompt,
                    "chosen": row["chosen"],
                    "rejected": row["rejected"],
                }
            )

    _write_jsonl(output_dir / "sft_train.jsonl", sft_rows)
    _write_jsonl(output_dir / "dpo_train.jsonl", dpo_rows)

    return {
        "raw_count": len(raw_records),
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "skipped_contaminated": skipped_contaminated,
        "skipped_duplicates": skipped_duplicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean SFT and DPO datasets.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw_samples.jsonl"))
    parser.add_argument("--golden", type=Path, default=Path("data/golden_set.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    stats = build_datasets(args.raw, args.golden, args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
