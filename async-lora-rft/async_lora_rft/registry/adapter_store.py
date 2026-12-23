"""Immutable SHA-256 adapter version registry for FTaaS multi-tenant lifecycle."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from async_lora_rft.schemas import AdapterStatus, AdapterVersionRecord


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
        return h.hexdigest()
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                h.update(str(child.relative_to(path)).encode("utf-8"))
                h.update(child.read_bytes())
        return h.hexdigest()
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()


class AdapterRegistry:
    """Append-only local JSON registry tracking tenant LoRA versions & promotion state."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "registry.json"
        if not self.index_path.exists():
            self.index_path.write_text("[]", encoding="utf-8")

    def list_records(self, tenant_id: str | None = None) -> list[AdapterVersionRecord]:
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        records = [AdapterVersionRecord(**item) for item in raw]
        if tenant_id is not None:
            records = [r for r in records if r.tenant_id == tenant_id]
        return records

    def register_snapshot(
        self,
        tenant_id: str,
        version: int,
        arm: str,
        path: str,
        step: int,
        status: AdapterStatus = "CANDIDATE",
        metrics: dict[str, Any] | None = None,
    ) -> AdapterVersionRecord:
        digest = _sha256_path(Path(path))
        record = AdapterVersionRecord(
            tenant_id=tenant_id,
            version=version,
            arm=arm,
            path=path,
            sha256=digest,
            created_at=datetime.now(timezone.utc).isoformat(),
            step=step,
            status=status,
            metrics=metrics or {},
        )
        records = self.list_records()
        records.append(record)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps([r.to_dict() for r in records], indent=2), encoding="utf-8")
        tmp.replace(self.index_path)
        return record

    def latest_promoted(self, tenant_id: str) -> AdapterVersionRecord | None:
        promoted = [r for r in self.list_records(tenant_id=tenant_id) if r.status == "PROMOTED"]
        return promoted[-1] if promoted else None
