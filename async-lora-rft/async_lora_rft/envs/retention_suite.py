"""Held-out Base Reasoning Retention Suite for NB-LoRA anti-forgetting verification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from async_lora_rft.schemas import SplitType


@dataclass(frozen=True)
class RetentionPrompt:
    """Single deterministic math or code-trace prompt for base capability retention."""

    prompt_id: str
    split: Literal["calibration", "unseen"]
    category: Literal["arithmetic", "code_trace"]
    prompt: str
    expected_answer: str


def _build_retention_prompts() -> list[RetentionPrompt]:
    prompts: list[RetentionPrompt] = []

    # 32 calibration prompts (used strictly by NB-LoRA to estimate base reasoning subspace).
    for i in range(16):
        a = 12 + i * 3
        b = 4 + (i % 5)
        c = 7 + (i % 4)
        ans = a * b - c
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_cal_math_{i}",
                split="calibration",
                category="arithmetic",
                prompt=(
                    f"A cluster processes {a} requests per minute across {b} nodes, "
                    f"while {c} requests time out. How many succeed in one minute? Reply with an integer."
                ),
                expected_answer=str(ans),
            )
        )
    for i in range(16):
        x0 = 3 + i
        step = (i % 4) + 2
        ans = x0 + 3 * step
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_cal_trace_{i}",
                split="calibration",
                category="code_trace",
                prompt=(
                    f"What does this Python snippet print?\n"
                    f"x = {x0}\nfor _ in range(3):\n    x += {step}\nprint(x)"
                ),
                expected_answer=str(ans),
            )
        )

    # 48 held-out evaluation prompts (24 multi-step arithmetic + 24 Python trace).
    for i in range(24):
        batches = 5 + (i % 6)
        gpus = 4 + (i % 3)
        tokens_per = 120 + i * 10
        dropped = 30 + i * 5
        ans = batches * gpus * tokens_per - dropped
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_eval_math_{i}",
                split="unseen",
                category="arithmetic",
                prompt=(
                    f"An async pool runs {batches} batches across {gpus} workers, generating "
                    f"{tokens_per} tokens per worker-batch, and evicts {dropped} stale tokens. "
                    "How many tokens remain? Reply with an integer."
                ),
                expected_answer=str(ans),
            )
        )
    for i in range(24):
        init = 10 + i
        mod = (i % 3) + 2
        acc = 0
        for k in range(1, 6):
            acc += (init + k) if (k % mod == 0) else 1
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_eval_trace_{i}",
                split="unseen",
                category="code_trace",
                prompt=(
                    f"What exact integer does this Python code print?\n"
                    f"acc = 0\nfor k in range(1, 6):\n"
                    f"    acc += ({init} + k) if k % {mod} == 0 else 1\nprint(acc)"
                ),
                expected_answer=str(acc),
            )
        )
    return prompts


_ALL_RETENTION_PROMPTS: list[RetentionPrompt] = _build_retention_prompts()


def get_retention_prompts(split: SplitType | None = None) -> list[RetentionPrompt]:
    """Return calibration (32) or held-out unseen (48) base reasoning prompts."""
    if split is None:
        return list(_ALL_RETENTION_PROMPTS)
    if split not in ("calibration", "unseen"):
        raise ValueError("Retention suite only defines 'calibration' and 'unseen' splits")
    return [p for p in _ALL_RETENTION_PROMPTS if p.split == split]


def evaluate_retention_answer(prompt: RetentionPrompt, raw_output: str) -> bool:
    """Extract final numeric token from output and compare against ground truth."""
    matches = re.findall(r"-?\d+", raw_output)
    if not matches:
        return False
    return matches[-1] == prompt.expected_answer
