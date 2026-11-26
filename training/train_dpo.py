"""Direct Preference Optimization (DPO) alignment script with CPU --dry-run validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from patchforge.config import DPOConfig, load_dpo_config


def _validate_dpo_inputs(cfg: DPOConfig) -> int:
    """Validate preference dataset exists and has prompt/chosen/rejected keys."""
    ds_path = Path(cfg.preference_dataset_path)
    if not ds_path.exists():
        raise FileNotFoundError(
            f"DPO dataset missing at {ds_path}. Run `python -m data.build_dataset` first."
        )
    rows = [
        json.loads(line)
        for line in ds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"DPO dataset is empty: {ds_path}")
    for idx, row in enumerate(rows):
        for key in ("prompt", "chosen", "rejected"):
            if key not in row:
                raise ValueError(f"Row {idx} missing '{key}' key")
    return len(rows)


def run_dpo(cfg: DPOConfig, dry_run: bool = False) -> dict[str, object]:
    """Execute DPO preference alignment or validate inputs in dry-run mode."""
    num_rows = _validate_dpo_inputs(cfg)
    if dry_run:
        return {
            "mode": "dry_run",
            "sft_model_dir": cfg.sft_model_dir,
            "num_preference_pairs": num_rows,
            "beta": cfg.beta,
            "output_dir": cfg.output_dir,
        }

    import torch
    from datasets import load_dataset
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer
    from trl import DPOConfig as TRLDPOConfig
    from trl import DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoPeftModelForCausalLM.from_pretrained(
        cfg.sft_model_dir,
        is_trainable=True,
        device_map="auto",
    )
    dataset = load_dataset("json", data_files=cfg.preference_dataset_path, split="train")

    training_args = TRLDPOConfig(
        output_dir=cfg.output_dir,
        beta=cfg.beta,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_length=cfg.max_length,
        max_prompt_length=cfg.max_prompt_length,
        bf16=torch.cuda.is_available(),
        logging_steps=5,
        save_strategy="epoch",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return {"mode": "trained", "output_dir": cfg.output_dir, "num_preference_pairs": num_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PatchForge DPO preference alignment.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/dpo.json"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data without GPU")
    args = parser.parse_args()

    cfg = load_dpo_config(args.config)
    result = run_dpo(cfg, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
