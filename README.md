# PatchForge — Execution-Verified Code-Repair SLM

> **Automated Python bug-repair pipeline combining QLoRA + DPO post-training, isolated sandbox verification, and GitHub Actions CI/CD evaluation gates.**

---

## System Architecture

```mermaid
flowchart LR
    Raw["Raw Bug-Fix Commits"] --> Curate["build_dataset.py\n(SHA-256 Dedup + Leakage Guard)"]
    Curate --> SFT["train_sft.py\n(4-bit QLoRA)"]
    SFT --> DPO["train_dpo.py\n(Preference Alignment)"]
    DPO --> Eval["benchmark_suite.py\n(PR Eval Gate)"]
    Golden["golden_set.jsonl\n(Held-out Repos)"] --> Eval
    Eval -->|"Pass@1 >= Threshold"| Serve["serving/app.py\n(/v1/patch + /metrics)"]
    Serve --> Sandbox["sandbox_runner.py\n(AST + Isolated Execution)"]
    Sandbox --> PR["github_pr_bot.py\n(Verified PR Diff)"]
```

---

## Key Engineering Highlights

1. **Train/Eval Contamination Prevention (`data/build_dataset.py`):**
   Enforces strict repository-level exclusion AND whitespace-normalized SHA-256 code-hash filtering against `data/golden_set.jsonl` so evaluation repos never leak into training.
2. **Two-Stage Post-Training (`training/train_sft.py` & `training/train_dpo.py`):**
   - **SFT (QLoRA 4-bit NF4):** Teaches the 1.5B–7B model minimal-diff bug repair.
   - **DPO:** Aligns the model to prefer sandbox-passing patches over syntactically plausible but failing patches.
3. **Execution-Grounded Verification (`evaluation/sandbox_runner.py`):**
   Every generated patch must pass `ast.parse` and isolated `python -I` subprocess test execution under strict timeouts before acceptance.
4. **GitHub Actions CI/CD Eval Gate (`.github/workflows/ci.yml`):**
   Every Pull Request runs unit tests, validates training dry-runs, verifies golden test integrity (`oracle` = 100%), and posts a Markdown benchmark report directly onto the PR.
5. **Observability (`serving/app.py`):**
   Exposes `/health`, `/v1/patch`, and Prometheus-format `/metrics` (`patchforge_requests_total`, `patchforge_patches_verified_total`, `patchforge_sandbox_failures_total`, `patchforge_latency_ms_sum`).

---

## Quickstart (Runs Locally on CPU in 30 Seconds)

```bash
# 1. Run unit & integration tests
python -m unittest discover -s tests -v

# 2. Build clean, deduplicated SFT & DPO datasets
python -m data.build_dataset

# 3. Validate training configs & dataset schemas (no GPU needed)
python -m training.train_sft --dry-run
python -m training.train_dpo --dry-run

# 4. Run evaluation benchmark (Oracle sanity check + Baseline)
python -m evaluation.benchmark_suite --backend oracle --min-pass-at-1 1.0 --fail-on-regression
python -m evaluation.benchmark_suite --backend baseline

# 5. Start the PatchForge HTTP API + Prometheus metrics
python -m serving.app --backend baseline --port 8000
```

### Full GPU Training (Colab / RunPod / Self-Hosted CUDA Runner)

```bash
pip install -r requirements-train.txt
python -m data.build_dataset
python -m training.train_sft
python -m training.train_dpo
python -m evaluation.benchmark_suite --backend hf:checkpoints/dpo-aligned --min-pass-at-1 0.6 --fail-on-regression
```

---

## Benchmark & Ablation Table (Update After Your GPU Run)

| Model Variant | AST Validity | Sandbox Pass@1 | p95 Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `heuristic-baseline` | 100.0% | 20.0% | ~45 ms | Deterministic rule baseline |
| `base-model-zero-shot` | _TBD_ | _TBD_ | _TBD_ | Run on GPU and record |
| `sft-qlora` | _TBD_ | _TBD_ | _TBD_ | After `train_sft.py` |
| `dpo-aligned` | _TBD_ | _TBD_ | _TBD_ | After `train_dpo.py` |
| `reference-oracle` | 100.0% | 100.0% | ~45 ms | Golden test integrity check |
