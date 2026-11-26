"""Unit and integration tests for PatchForge (compatible with unittest and pytest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data.build_dataset import build_datasets
from evaluation.benchmark_suite import render_markdown_report, run_benchmark
from evaluation.sandbox_runner import is_valid_python, verify_patch
from patchforge.config import load_dpo_config, load_sft_config
from patchforge.model_adapter import load_generator
from serving.app import PatchService
from training.train_dpo import run_dpo
from training.train_sft import run_sft

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPatchForgePipeline(unittest.TestCase):
    def test_dataset_builder_blocks_contamination_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            golden = tmp_path / "golden.jsonl"
            raw = tmp_path / "raw.jsonl"
            out_dir = tmp_path / "processed"

            golden.write_text(
                json.dumps(
                    {
                        "id": "g1",
                        "repo": "eval-org/secret-repo",
                        "buggy_code": "def f(x):\n    return 1 / x\n",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            raw_rows = [
                {
                    "id": "leak-repo",
                    "repo": "eval-org/secret-repo",
                    "issue_description": "leaked repo",
                    "buggy_code": "def other():\n    return 1\n",
                    "chosen": "def other():\n    return 2\n",
                    "rejected": "def other():\n    return 0\n",
                },
                {
                    "id": "leak-hash",
                    "repo": "train-org/clean-repo",
                    "issue_description": "same code as golden",
                    "buggy_code": "def f(x):\n    return 1/x\n",
                    "chosen": "def f(x):\n    return 0\n",
                    "rejected": "def f(x):\n    return 1\n",
                },
                {
                    "id": "valid-1",
                    "repo": "train-org/clean-repo",
                    "issue_description": "valid fix",
                    "buggy_code": "def add(a, b):\n    return a - b\n",
                    "chosen": "def add(a, b):\n    return a + b\n",
                    "rejected": "def add(a, b):\n    return a * b\n",
                },
                {
                    "id": "dup-1",
                    "repo": "train-org/another-repo",
                    "issue_description": "duplicate of valid-1",
                    "buggy_code": "def add(a,b):\n    return a-b\n",
                    "chosen": "def add(a, b):\n    return a + b\n",
                    "rejected": "def add(a, b):\n    return a * b\n",
                },
            ]
            raw.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

            stats = build_datasets(raw, golden, out_dir)
            self.assertEqual(stats["sft_count"], 1)
            self.assertEqual(stats["dpo_count"], 1)
            self.assertEqual(stats["skipped_contaminated"], 2)
            self.assertEqual(stats["skipped_duplicates"], 1)

    def test_sandbox_runner_handles_pass_fail_syntax_and_timeout(self) -> None:
        self.assertFalse(is_valid_python("def broken(:\n    pass"))

        bad_syntax = verify_patch("def broken(:", "assert True")
        self.assertFalse(bad_syntax.ast_valid)
        self.assertFalse(bad_syntax.passed)

        failing = verify_patch("def inc(x):\n    return x\n", "assert inc(1) == 2")
        self.assertTrue(failing.ast_valid)
        self.assertFalse(failing.passed)

        passing = verify_patch("def inc(x):\n    return x + 1\n", "assert inc(1) == 2")
        self.assertTrue(passing.ast_valid)
        self.assertTrue(passing.passed)

        timed_out = verify_patch(
            "import time\ndef spin():\n    time.sleep(2)\n",
            "spin()",
            timeout_seconds=0.2,
        )
        self.assertTrue(timed_out.timed_out)
        self.assertFalse(timed_out.passed)

    def test_golden_oracle_passes_100_percent_and_baseline_runs(self) -> None:
        golden = REPO_ROOT / "data" / "golden_set.jsonl"
        oracle_summary, details = run_benchmark(golden, load_generator("oracle"))
        self.assertEqual(oracle_summary.pass_at_1, 1.0)
        self.assertEqual(oracle_summary.ast_valid_rate, 1.0)
        report = render_markdown_report(oracle_summary, details)
        self.assertIn("PatchForge Automated Evaluation Report", report)

        baseline_summary, _ = run_benchmark(golden, load_generator("baseline"))
        self.assertGreaterEqual(baseline_summary.pass_at_1, 0.2)
        self.assertLess(baseline_summary.pass_at_1, 1.0)

    def test_training_dry_run_validates_configs_and_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "processed"
            build_datasets(
                REPO_ROOT / "data" / "raw_samples.jsonl",
                REPO_ROOT / "data" / "golden_set.jsonl",
                out_dir,
            )
            sft_cfg = load_sft_config(REPO_ROOT / "training" / "configs" / "sft_qlora.json")
            sft_cfg = type(sft_cfg)(
                **{**sft_cfg.__dict__, "dataset_path": str(out_dir / "sft_train.jsonl")}
            )
            sft_res = run_sft(sft_cfg, dry_run=True)
            self.assertEqual(sft_res["mode"], "dry_run")
            self.assertEqual(sft_res["num_examples"], 5)

            dpo_cfg = load_dpo_config(REPO_ROOT / "training" / "configs" / "dpo.json")
            dpo_cfg = type(dpo_cfg)(
                **{**dpo_cfg.__dict__, "preference_dataset_path": str(out_dir / "dpo_train.jsonl")}
            )
            dpo_res = run_dpo(dpo_cfg, dry_run=True)
            self.assertEqual(dpo_res["mode"], "dry_run")
            self.assertEqual(dpo_res["num_preference_pairs"], 5)

    def test_patch_service_and_metrics(self) -> None:
        service = PatchService(load_generator("baseline"))
        self.assertEqual(service.health()["status"], "ok")
        res = service.patch(
            buggy_code="def avg(xs: list[float]) -> float:\n    return sum(xs) / len(xs)\n",
            issue_description="Empty list crashes avg",
            test_code="assert avg([]) == 0.0\nassert avg([2.0, 4.0]) == 3.0\n",
        )
        self.assertTrue(res["verified"])
        metrics = service.prometheus_metrics()
        self.assertIn("patchforge_requests_total 1", metrics)
        self.assertIn("patchforge_patches_verified_total 1", metrics)


if __name__ == "__main__":
    unittest.main()
