"""Model inference adapters for baseline, oracle sanity checks, and fine-tuned checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from patchforge.prompts import format_repair_prompt, strip_code_fences


class PatchGenerator(Protocol):
    """Protocol implemented by all PatchForge code-repair backends."""

    name: str

    def generate_fix(
        self,
        buggy_code: str,
        issue_description: str,
        test_code: str = "",
        reference_fix: str = "",
    ) -> str:
        """Return a candidate fixed Python snippet."""


@dataclass
class HeuristicBaselineGenerator:
    """Simple CPU-only rule baseline to benchmark fine-tuned models against."""

    name: str = "heuristic-baseline"

    def generate_fix(
        self,
        buggy_code: str,
        issue_description: str,
        test_code: str = "",
        reference_fix: str = "",
    ) -> str:
        # Intentionally minimal heuristic: handles empty-list ZeroDivisionError only.
        if "/ len(" in buggy_code and "if not " not in buggy_code:
            lines = buggy_code.splitlines()
            if len(lines) >= 2 and lines[0].startswith("def "):
                param = lines[0].split("(")[1].split(":")[0].strip()
                return (
                    f"{lines[0]}\n"
                    f"    if not {param}:\n"
                    f"        return 0.0\n"
                    + "\n".join(lines[1:])
                )
        return buggy_code


@dataclass
class ReferenceOracleGenerator:
    """Sanity-check backend that returns the golden reference_fix to verify test integrity."""

    name: str = "reference-oracle"

    def generate_fix(
        self,
        buggy_code: str,
        issue_description: str,
        test_code: str = "",
        reference_fix: str = "",
    ) -> str:
        return reference_fix or buggy_code


class HuggingFacePatchGenerator:
    """Loads a fine-tuned Transformers / PEFT checkpoint for real patch generation."""

    def __init__(self, model_dir: str, max_new_tokens: int = 256) -> None:
        self.name = f"hf:{model_dir}"
        self.model_dir = model_dir
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            device_map="auto",
        )

    def generate_fix(
        self,
        buggy_code: str,
        issue_description: str,
        test_code: str = "",
        reference_fix: str = "",
    ) -> str:
        self._lazy_load()
        assert self._tokenizer is not None and self._model is not None
        prompt = format_repair_prompt(buggy_code, issue_description, test_code)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        decoded = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return strip_code_fences(decoded)


def load_generator(backend: str) -> PatchGenerator:
    """Factory returning a PatchGenerator from 'baseline', 'oracle', or 'hf:<path>'."""
    if backend == "baseline":
        return HeuristicBaselineGenerator()
    if backend == "oracle":
        return ReferenceOracleGenerator()
    if backend.startswith("hf:"):
        return HuggingFacePatchGenerator(model_dir=backend[3:])
    raise ValueError(f"Unsupported backend '{backend}'. Use 'baseline', 'oracle', or 'hf:<dir>'.")
