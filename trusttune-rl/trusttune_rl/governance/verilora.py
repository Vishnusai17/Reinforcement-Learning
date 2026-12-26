"""VeriLoRA (arXiv:2508.21393, NDSS 2026) cryptographic lineage & integrity ledger."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from trusttune_rl.types import LedgerEntry


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return sha256_text(canonical)


def compute_merkle_root(leaves: Sequence[str]) -> str:
    """Compute canonical binary SHA-256 Merkle root over ordered dataset/episode records."""
    if not leaves:
        return sha256_text("EMPTY_MERKLE_TREE")
    nodes = [sha256_text(leaf) for leaf in leaves]
    while len(nodes) > 1:
        if len(nodes) % 2 == 1:
            nodes.append(nodes[-1])
        next_level: List[str] = []
        for idx in range(0, len(nodes), 2):
            next_level.append(sha256_text(nodes[idx] + nodes[idx + 1]))
        nodes = next_level
    return nodes[0]


def _entry_payload_for_hash(entry: LedgerEntry) -> Dict[str, Any]:
    return {
        "step": entry.step,
        "tenant_id": entry.tenant_id,
        "arm_name": entry.arm_name,
        "adapter_version": entry.adapter_version,
        "base_hash": entry.base_hash,
        "dataset_merkle_root": entry.dataset_merkle_root,
        "verifier_sha256": entry.verifier_sha256,
        "adapter_sha256": entry.adapter_sha256,
        "prev_ledger_hash": entry.prev_ledger_hash,
        "subspace_leakage": round(entry.subspace_leakage, 8),
        "nb_rank_invariant_ok": entry.nb_rank_invariant_ok,
        "norm_bound_ok": entry.norm_bound_ok,
        "canary_audit_pass": entry.canary_audit_pass,
        "ostrom_status": entry.ostrom_status,
        "promotion_status": entry.promotion_status,
        "timestamp": round(entry.timestamp, 6),
        "proof_metadata": entry.proof_metadata,
    }


class VeriLoRALedger:
    """Append-only tamper-evident adapter lineage ledger with VeriLoRA structural commitments."""

    GENESIS_HASH = "0" * 64

    def __init__(self, ledger_dir: Path | str | None = None) -> None:
        self.ledger_dir = Path(ledger_dir) if ledger_dir is not None else None
        self.entries: List[LedgerEntry] = []
        if self.ledger_dir is not None:
            self.ledger_dir.mkdir(parents=True, exist_ok=True)
            ledger_file = self.ledger_dir / "verilora_ledger.json"
            if ledger_file.is_file():
                raw = json.loads(ledger_file.read_text(encoding="utf-8"))
                self.entries = [LedgerEntry(**item) for item in raw]

    def tip_hash(self) -> str:
        if not self.entries:
            return self.GENESIS_HASH
        return self.entries[-1].entry_hash

    def append_commitment(
        self,
        *,
        step: int,
        tenant_id: str,
        arm_name: str,
        adapter_version: int,
        base_hash: str,
        dataset_merkle_root: str,
        verifier_sha256: str,
        adapter_sha256: str,
        subspace_leakage: float,
        nb_rank_invariant_ok: bool,
        norm_bound_ok: bool,
        canary_audit_pass: bool,
        ostrom_status: str,
        promotion_status: str,
        proof_metadata: Dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> LedgerEntry:
        """Create and persist a cryptographically chained VeriLoRA lineage record."""
        prev_hash = self.tip_hash()
        ts = time.time() if timestamp is None else timestamp
        meta = dict(proof_metadata or {})
        entry = LedgerEntry(
            step=step,
            tenant_id=tenant_id,
            arm_name=arm_name,
            adapter_version=adapter_version,
            base_hash=base_hash,
            dataset_merkle_root=dataset_merkle_root,
            verifier_sha256=verifier_sha256,
            adapter_sha256=adapter_sha256,
            prev_ledger_hash=prev_hash,
            entry_hash="",
            subspace_leakage=float(subspace_leakage),
            nb_rank_invariant_ok=bool(nb_rank_invariant_ok),
            norm_bound_ok=bool(norm_bound_ok),
            canary_audit_pass=bool(canary_audit_pass),
            ostrom_status=ostrom_status,
            promotion_status=promotion_status,
            timestamp=ts,
            proof_metadata=meta,
        )
        entry.entry_hash = sha256_json(_entry_payload_for_hash(entry))
        self.entries.append(entry)
        self.save()
        return entry

    def verify_chain(self) -> Tuple[bool, List[str]]:
        """Cryptographically verify the hash chain and structural invariants across all entries."""
        errors: List[str] = []
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(self.entries):
            if entry.prev_ledger_hash != expected_prev:
                errors.append(
                    f"Entry {idx} ({entry.tenant_id} v{entry.adapter_version}): "
                    f"prev_ledger_hash mismatch"
                )
            recomputed = sha256_json(_entry_payload_for_hash(entry))
            if entry.entry_hash != recomputed:
                errors.append(
                    f"Entry {idx} ({entry.tenant_id} v{entry.adapter_version}): "
                    f"entry_hash tampered or corrupted"
                )
            if entry.promotion_status == "PROMOTED":
                if not entry.canary_audit_pass:
                    errors.append(f"Entry {idx}: PROMOTED without canary_audit_pass")
                if not entry.norm_bound_ok:
                    errors.append(f"Entry {idx}: PROMOTED with failed norm_bound_ok")
            expected_prev = entry.entry_hash
        return len(errors) == 0, errors

    def last_promoted_entry(self, tenant_id: str) -> LedgerEntry | None:
        for entry in reversed(self.entries):
            if entry.tenant_id == tenant_id and entry.promotion_status == "PROMOTED":
                return entry
        return None

    def save(self) -> None:
        if self.ledger_dir is None:
            return
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        out = [asdict(e) for e in self.entries]
        (self.ledger_dir / "verilora_ledger.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8"
        )
