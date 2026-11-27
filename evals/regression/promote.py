"""Explicit baseline promotion CLI (never automatic).

Promotes a verified candidate regression run to the frozen baseline path after
validating required metadata and requiring explicit --confirm + --reason flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

REGRESSION_DIR = os.path.dirname(os.path.abspath(__file__))
BASELINES_DIR = os.path.join(REGRESSION_DIR, "baselines")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def promote_baseline(
    candidate_path: str,
    baseline_path: str,
    reason: str,
    confirm: bool = False,
) -> dict[str, Any]:
    if not confirm:
        raise ValueError("Refusing to promote baseline without --confirm.")
    if not reason.strip():
        raise ValueError("Refusing to promote baseline without a non-empty --reason.")

    with open(candidate_path, encoding="utf-8") as f:
        candidate = json.load(f)

    meta = candidate.get("metadata", {})
    for key in ("git_sha", "golden_sha256_lf", "generator_model", "judge_model"):
        if not meta.get(key):
            raise ValueError(f"Candidate metadata missing required field: {key}")

    judge = str(meta.get("judge_model") or "")
    if judge.endswith("-latest"):
        raise ValueError(f"Cannot promote baseline with unpinned judge_model: {judge!r}")

    expected_n = meta.get("expected_n")
    scored_n = meta.get("scored_n")
    if expected_n is not None and scored_n is not None and int(scored_n) != int(expected_n):
        raise ValueError(
            f"Refusing to promote incomplete run: scored_n={scored_n} != expected_n={expected_n}"
        )

    if int(meta.get("error_count", 0) or 0) > 0 or bool(meta.get("had_429", False)):
        raise ValueError(
            f"Refusing to promote run with errors/429s: error_count={meta.get('error_count')}, had_429={meta.get('had_429')}"
        )

    if candidate.get("tier") == "FULL" and int(meta.get("cache_hits", 0) or 0) > 0:
        raise ValueError(
            f"Refusing to promote FULL baseline with cache_hits={meta.get('cache_hits')} > 0"
        )

    prev_sha = _file_sha256(baseline_path) if os.path.exists(baseline_path) else None

    promoted = dict(candidate)
    promoted["promotion"] = {
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "promoted_from": os.path.abspath(candidate_path),
        "reason": reason.strip(),
        "previous_baseline_sha256": prev_sha,
    }

    os.makedirs(os.path.dirname(os.path.abspath(baseline_path)), exist_ok=True)
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(promoted, f, indent=2)

    return promoted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly promote a candidate run to baseline.")
    parser.add_argument("--candidate", required=True, help="Path to candidate JSON")
    parser.add_argument("--baseline", required=True, help="Target baseline JSON path")
    parser.add_argument("--reason", required=True, help="Human-readable reason for re-baselining")
    parser.add_argument("--confirm", action="store_true", help="Required flag to confirm promotion")
    args = parser.parse_args(argv)

    try:
        promoted = promote_baseline(
            args.candidate,
            args.baseline,
            reason=args.reason,
            confirm=args.confirm,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    meta = promoted["metadata"]
    print(
        f"Promoted {args.candidate} -> {args.baseline}\n"
        f"  git_sha:          {meta['git_sha']}\n"
        f"  golden_sha256_lf: {meta['golden_sha256_lf']}\n"
        f"  reason:           {promoted['promotion']['reason']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
