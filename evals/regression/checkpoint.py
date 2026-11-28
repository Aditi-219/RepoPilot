"""Per-row checkpoint/resume manager for FULL regression runs.

Persists per-question scores keyed by (run_id, metadata_hash). A re-run scores
only missing or previously-errored rows and refuses to resume if metadata
differs. Resumed rows do NOT count as judge cache_hits.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any


class CheckpointMetadataError(ValueError):
    """Raised when a checkpoint file's metadata_hash does not match the current run."""


def compute_metadata_hash(meta: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 over the run-identifying metadata fields."""
    canonical = {
        "golden_sha256_lf": meta.get("golden_sha256_lf", ""),
        "generator_model": meta.get("generator_model", ""),
        "judge_model": meta.get("judge_model", ""),
        "prompt_version": meta.get("prompt_version", "v1"),
        "contexts_mode": meta.get("contexts_mode", ""),
        "sub_suite": meta.get("sub_suite", ""),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class RunCheckpoint:
    """Manages per-row checkpoint persistence and resume validation."""

    def __init__(self, path: str, run_id: str, metadata_hash: str) -> None:
        self.path = path
        self.run_id = run_id
        self.metadata_hash = metadata_hash
        self.data: dict[str, Any] = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                existing = json.load(f)
            existing_hash = existing.get("metadata_hash")
            if existing_hash != self.metadata_hash:
                raise CheckpointMetadataError(
                    f"Checkpoint metadata mismatch for {self.path}: "
                    f"checkpoint={existing_hash!r} != current={self.metadata_hash!r}"
                )
            return existing
        return {
            "run_id": self.run_id,
            "metadata_hash": self.metadata_hash,
            "rows": {},
            "refusals": {},
        }

    def _flush(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp_path, self.path)

    def get_complete_row(
        self, qid: str, required_metrics: list[str]
    ) -> dict[str, Any] | None:
        row = self.data.get("rows", {}).get(qid)
        if not isinstance(row, dict):
            return None
        scores = row.get("scores", {})
        for m in required_metrics:
            m_data = scores.get(m)
            if not isinstance(m_data, dict) or m_data.get("score") is None or m_data.get("error"):
                return None
        return row

    def save_row(self, qid: str, row: dict[str, Any]) -> None:
        self.data.setdefault("rows", {})[qid] = row
        self._flush()

    def get_refusal(self, qid: str) -> dict[str, Any] | None:
        row = self.data.get("refusals", {}).get(qid)
        if not isinstance(row, dict):
            return None
        if row.get("error"):
            return None
        return row

    def save_refusal(self, qid: str, row: dict[str, Any]) -> None:
        self.data.setdefault("refusals", {})[qid] = row
        self._flush()
