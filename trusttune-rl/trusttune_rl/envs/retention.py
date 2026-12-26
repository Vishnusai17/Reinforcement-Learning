"""Base reasoning retention suite (calibration for NB-LoRA + held-out unseen evaluation)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class RetentionPrompt:
    prompt_id: str
    split: str  # "calibration" | "unseen"
    category: str  # "arithmetic" | "code_trace"
    prompt: str
    expected_answer: str


def _build_arithmetic_prompts() -> List[RetentionPrompt]:
    prompts: List[RetentionPrompt] = []
    # 16 calibration + 16 unseen disjoint integer arithmetic problems
    for idx in range(32):
        split = "calibration" if idx < 16 else "unseen"
        a = 13 + idx * 3
        b = 7 + (idx % 9) * 2
        c = 5 + (idx % 5)
        ans = (a * b) - c
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_arith_{idx}",
                split=split,
                category="arithmetic",
                prompt=f"Compute ({a} * {b}) - {c}. Reply with the exact integer inside <answer>...</answer>.",
                expected_answer=str(ans),
            )
        )
    return prompts


def _build_code_trace_prompts() -> List[RetentionPrompt]:
    prompts: List[RetentionPrompt] = []
    # 16 calibration + 16 unseen deterministic Python snippet output traces (strictly disjoint)
    for idx in range(32):
        split = "calibration" if idx < 16 else "unseen"
        start = 2 + idx * 2
        step = 3 + (idx % 4)
        total = sum(range(start, start + 4 * step, step))
        prompts.append(
            RetentionPrompt(
                prompt_id=f"ret_trace_{idx}",
                split=split,
                category="code_trace",
                prompt=(
                    f"What integer does `sum(range({start}, {start + 4 * step}, {step}))` evaluate to? "
                    "Reply with the exact integer inside <answer>...</answer>."
                ),
                expected_answer=str(total),
            )
        )
    return prompts


_ALL_RETENTION: List[RetentionPrompt] = _build_arithmetic_prompts() + _build_code_trace_prompts()


def get_retention_prompts(split: str = "unseen") -> List[RetentionPrompt]:
    """Return disjoint calibration (32) or unseen (32) retention prompts."""
    return [p for p in _ALL_RETENTION if p.split == split]


_ANSWER_TAG_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>", re.IGNORECASE)
_INT_RE = re.compile(r"-?\d+")


def check_retention_answer(response_text: str, expected_answer: str) -> bool:
    """Extract numeric answer from <answer>...</answer> or trailing integer."""
    m = _ANSWER_TAG_RE.search(response_text)
    if m:
        return m.group(1).strip() == expected_answer.strip()
    nums = _INT_RE.findall(response_text)
    if not nums:
        return False
    return nums[-1].strip() == expected_answer.strip()
