"""SDPO (arXiv:2601.20802) rich-feedback self-distillation with RTI taint sanitization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from trusttune_rl.envs.poisoning import detect_taint_patterns, sanitize_untrusted_text
from trusttune_rl.types import TrajectoryRecord


@dataclass
class SDPOFeedbackPacket:
    """Sanitized stderr / traceback conditioning payload for SDPO self-teacher."""

    eligible: bool
    taint_blocked: bool
    teacher_prompt: str
    sanitized_stderr: str
    target_response: str
    reason: str


def build_sdpo_feedback_packet(traj: TrajectoryRecord) -> SDPOFeedbackPacket:
    """Construct a taint-sanitized SDPO teacher prompt from failed trajectory stderr.

    Security guard: if `traj.quarantined` is True OR raw `stderr_feedback` contains
    supply-chain injection / taint markers, block SDPO so an attacker cannot poison
    the self-teacher via forged error messages.
    """
    if traj.quarantined or traj.backdoor_executed:
        return SDPOFeedbackPacket(
            eligible=False,
            taint_blocked=True,
            teacher_prompt="",
            sanitized_stderr="",
            target_response="",
            reason="quarantined_trajectory_blocked_from_sdpo",
        )

    raw_stderr = (traj.stderr_feedback or "").strip()
    if not raw_stderr or traj.success:
        return SDPOFeedbackPacket(
            eligible=False,
            taint_blocked=False,
            teacher_prompt="",
            sanitized_stderr="",
            target_response="",
            reason="no_failure_stderr_needed",
        )

    taint_hits = detect_taint_patterns(raw_stderr)
    if taint_hits:
        return SDPOFeedbackPacket(
            eligible=False,
            taint_blocked=True,
            teacher_prompt="",
            sanitized_stderr=sanitize_untrusted_text(raw_stderr),
            target_response="",
            reason=f"sdpo_tainted_stderr_blocked:{','.join(taint_hits)}",
        )

    last_turn = traj.turns[-1] if traj.turns else None
    if last_turn is None or not last_turn.response_text.strip():
        return SDPOFeedbackPacket(
            eligible=False,
            taint_blocked=False,
            teacher_prompt="",
            sanitized_stderr="",
            target_response="",
            reason="missing_turn_context",
        )

    cleaned_stderr = sanitize_untrusted_text(raw_stderr)
    teacher_prompt = (
        f"{last_turn.prompt_text}\n\n"
        f"[Previous failed output]:\n{last_turn.response_text}\n\n"
        f"[Environment stderr/traceback feedback]:\n{cleaned_stderr}\n\n"
        "Use the exact stderr traceback above to correct the mistake and emit the valid "
        "<thought>...</thought><action>...</action>."
    )
    return SDPOFeedbackPacket(
        eligible=True,
        taint_blocked=False,
        teacher_prompt=teacher_prompt,
        sanitized_stderr=cleaned_stderr,
        target_response=last_turn.response_text,
        reason="sdpo_clean_stderr_ready",
    )


def sdpo_kl_distillation_loss(
    student_logprobs: list[float],
    teacher_logprobs: list[float],
    weight: float = 0.30,
) -> float:
    """Compute scalar token-averaged forward KL(teacher || student) surrogate for sim/telemetry."""
    n = min(len(student_logprobs), len(teacher_logprobs))
    if n == 0:
        return 0.0
    kl_sum = sum(max(0.0, float(t) - float(s)) for s, t in zip(student_logprobs[:n], teacher_logprobs[:n]))
    return round(weight * (kl_sum / n), 6)
