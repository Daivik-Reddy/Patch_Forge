"""Typed configuration loaders for PatchForge training and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SFTConfig:
    """Configuration for QLoRA Supervised Fine-Tuning."""

    base_model: str
    dataset_path: str
    output_dir: str
    max_seq_length: int = 1024
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42


@dataclass(frozen=True)
class DPOConfig:
    """Configuration for Direct Preference Optimization."""

    sft_model_dir: str
    preference_dataset_path: str
    output_dir: str
    beta: float = 0.1
    learning_rate: float = 5e-5
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_length: int = 1024
    max_prompt_length: int = 512
    seed: int = 42


def load_json_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file and validate it is a mapping."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}")
    return data


def load_sft_config(path: str | Path) -> SFTConfig:
    """Load and validate an SFTConfig from disk."""
    return SFTConfig(**load_json_config(path))


def load_dpo_config(path: str | Path) -> DPOConfig:
    """Load and validate a DPOConfig from disk."""
    return DPOConfig(**load_json_config(path))
