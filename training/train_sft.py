"""QLoRA Supervised Fine-Tuning (SFT) script with CPU --dry-run validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from patchforge.config import SFTConfig, load_sft_config


def _validate_sft_inputs(cfg: SFTConfig) -> int:
    """Validate dataset exists and has required SFT keys; return row count."""
    ds_path = Path(cfg.dataset_path)
    if not ds_path.exists():
        raise FileNotFoundError(
            f"SFT dataset missing at {ds_path}. Run `python -m data.build_dataset` first."
        )
    rows = [
        json.loads(line)
        for line in ds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"SFT dataset is empty: {ds_path}")
    for idx, row in enumerate(rows):
        if "prompt" not in row or "completion" not in row:
            raise ValueError(f"Row {idx} missing 'prompt' or 'completion' key")
    return len(rows)


def run_sft(cfg: SFTConfig, dry_run: bool = False) -> dict[str, object]:
    """Execute QLoRA SFT training, or validate config/data in dry-run mode."""
    num_rows = _validate_sft_inputs(cfg)
    if dry_run:
        return {
            "mode": "dry_run",
            "base_model": cfg.base_model,
            "num_examples": num_rows,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "output_dir": cfg.output_dir,
        }

    # Heavy GPU libraries are imported lazily so CI/CPU environments can still test & dry-run.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig as TRLSFTConfig
    from trl import SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    dataset = load_dataset("json", data_files=cfg.dataset_path, split="train")
    dataset = dataset.map(lambda r: {"text": f"{r['prompt']}{r['completion']}{tokenizer.eos_token}"})

    training_args = TRLSFTConfig(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_seq_length=cfg.max_seq_length,
        dataset_text_field="text",
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        args=training_args,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return {"mode": "trained", "output_dir": cfg.output_dir, "num_examples": num_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PatchForge QLoRA SFT training.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/sft_qlora.json"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data without GPU")
    args = parser.parse_args()

    cfg = load_sft_config(args.config)
    result = run_sft(cfg, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
