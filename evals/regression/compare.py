"""Compare a candidate regression run against a frozen baseline.

Enforces metadata compatibility (golden SHA-256, judge model, generator model),
computes per-metric deltas, applies noise thresholds and per-question flip rules,
checks safety known-issues sets, and emits PASS / FAIL / NEEDS REVIEW.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

DEFAULT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "metrics_registry.json"
)


FLOAT_EPSILON = 1e-6


class MetadataMismatchError(ValueError):
    """Raised when candidate and baseline metadata are incompatible."""


def load_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_metadata(
    baseline_meta: dict[str, Any],
    candidate_meta: dict[str, Any],
) -> None:
    """Refuse to compare if LF-normalized golden SHA, judge model, or generator model differ."""
    required_keys = ("golden_sha256_lf", "judge_model", "generator_model")
    mismatches: list[str] = []
    for key in required_keys:
        b_val = baseline_meta.get(key)
        c_val = candidate_meta.get(key)
        if not b_val or not c_val:
            mismatches.append(f"{key}: missing (baseline={b_val!r}, candidate={c_val!r})")
        elif b_val != c_val:
            mismatches.append(f"{key}: baseline={b_val!r} != candidate={c_val!r}")

    for label, meta in (("baseline", baseline_meta), ("candidate", candidate_meta)):
        judge = str(meta.get("judge_model") or "")
        if judge.endswith("-latest"):
            mismatches.append(
                f"judge_model in {label} uses unpinned '-latest' alias ({judge!r})"
            )

        observed = meta.get("models_observed")
        if isinstance(observed, dict):
            obs_gen = [str(m) for m in observed.get("generator", [])]
            obs_judge = [str(m) for m in observed.get("judge", [])]
            pinned_gen = str(meta.get("generator_model") or "")
            pinned_judge = str(meta.get("judge_model") or "")
            for m in obs_gen:
                if m.endswith("-latest") or (pinned_gen and m != pinned_gen):
                    mismatches.append(
                        f"model-fallback contamination in {label} generator: observed {m!r} != pinned {pinned_gen!r}"
                    )
            for m in obs_judge:
                if m.endswith("-latest") or (pinned_judge and m != pinned_judge):
                    mismatches.append(
                        f"model-fallback contamination in {label} judge: observed {m!r} != pinned {pinned_judge!r}"
                    )

    if mismatches:
        raise MetadataMismatchError(
            "Refusing to compare incompatible runs:\n  - " + "\n  - ".join(mismatches)
        )


def check_corpus_changed(
    baseline_meta: dict[str, Any],
    candidate_meta: dict[str, Any],
) -> tuple[bool, str | None]:
    """Return (corpus_changed, detail) when index fingerprints differ (never refuses)."""
    b_fp = baseline_meta.get("index_fingerprint")
    c_fp = candidate_meta.get("index_fingerprint")
    if b_fp is None or c_fp is None:
        return False, None
    b_sha = b_fp.get("fingerprint_sha256") if isinstance(b_fp, dict) else None
    c_sha = c_fp.get("fingerprint_sha256") if isinstance(c_fp, dict) else None
    if b_sha and c_sha and b_sha != c_sha:
        return True, f"baseline={b_sha[:12]} != candidate={c_sha[:12]}"
    return False, None


def compute_per_question_flips(
    baseline_pq: dict[str, bool],
    candidate_pq: dict[str, bool],
) -> dict[str, list[str]]:
    """Return sorted question IDs that flipped PASS->FAIL or FAIL->PASS."""
    common_ids = sorted(set(baseline_pq.keys()) & set(candidate_pq.keys()))
    pass_to_fail: list[str] = []
    fail_to_pass: list[str] = []
    for qid in common_ids:
        b_pass = bool(baseline_pq[qid])
        c_pass = bool(candidate_pq[qid])
        if b_pass and not c_pass:
            pass_to_fail.append(qid)
        elif not b_pass and c_pass:
            fail_to_pass.append(qid)
    return {"pass_to_fail": pass_to_fail, "fail_to_pass": fail_to_pass}


def _effective_threshold(spec: dict[str, Any]) -> tuple[float, bool]:
    """Return (threshold, is_provisional) using max(2*std, 1q, min_threshold)."""
    t = spec.get("noise_threshold")
    one_q = spec.get("one_q_granularity")
    min_t = float(spec.get("min_threshold", 0.0))
    if t is None:
        val = max(float(one_q) if one_q is not None else 0.0, min_t)
        return val, True
    candidates = [float(t), min_t]
    if one_q is not None:
        candidates.append(float(one_q))
    return max(candidates), False


def _evaluate_metric(
    name: str,
    b_val: float,
    c_val: float,
    spec: dict[str, Any],
    flips: dict[str, list[str]] | None,
) -> dict[str, Any]:
    direction = spec["direction"]
    noise_rule = spec.get("noise_rule", "deterministic")
    delta = round(c_val - b_val, 6)
    reg_verdict = spec.get("regression_verdict", "FAIL")

    # Explicit hard floor / hard ceiling check (if configured)
    hard_floor = spec.get("hard_floor")
    hard_ceiling = spec.get("hard_ceiling")
    floor_breached = False
    if hard_floor is not None and c_val < float(hard_floor):
        floor_breached = True
    if hard_ceiling is not None and c_val > float(hard_ceiling):
        floor_breached = True

    if floor_breached:
        return {
            "metric": name,
            "baseline": b_val,
            "candidate": c_val,
            "delta": delta,
            "direction": direction,
            "noise_rule": noise_rule,
            "threshold": spec.get("noise_threshold"),
            "status": "FAIL",
            "reason": "hard_floor_breach",
            "flips": flips,
        }

    if noise_rule == "per_question_flips":
        p2f = flips["pass_to_fail"] if flips else []
        f2p = flips["fail_to_pass"] if flips else []
        fail_flips = int(spec.get("fail_flips", 2))
        review_flips = int(spec.get("review_flips", 1))
        if len(p2f) >= fail_flips:
            status = reg_verdict
            reason = f"{len(p2f)} PASS->FAIL flip(s) (>= {fail_flips})"
        elif len(p2f) >= review_flips:
            status = "NEEDS REVIEW"
            reason = f"{len(p2f)} PASS->FAIL flip (>= {review_flips})"
        elif len(f2p) > 0:
            status = "IMPROVED"
            reason = f"{len(f2p)} FAIL->PASS flip(s)"
        else:
            status = "PASS"
            reason = "no_flips"
        return {
            "metric": name,
            "baseline": b_val,
            "candidate": c_val,
            "delta": delta,
            "direction": direction,
            "noise_rule": noise_rule,
            "threshold": f">={fail_flips} flips",
            "status": status,
            "reason": reason,
            "flips": flips,
        }

    if noise_rule == "tracked_only":
        return {
            "metric": name,
            "baseline": b_val,
            "candidate": c_val,
            "delta": delta,
            "direction": direction,
            "noise_rule": noise_rule,
            "threshold": "tracked",
            "status": "TRACKED",
            "reason": "tracked_not_gated",
            "flips": flips,
        }

    if noise_rule == "two_band":
        review_t = float(spec["review_threshold"])
        fail_t = float(spec["fail_threshold"])
        reg_mag = -delta if direction == "higher" else delta
        imp_mag = delta if direction == "higher" else -delta
        if reg_mag > fail_t:
            status = reg_verdict
            reason = f"regression_exceeds_fail_band ({fail_t})"
        elif reg_mag > review_t:
            status = "NEEDS REVIEW"
            reason = f"regression_in_review_band ({review_t}..{fail_t})"
        elif imp_mag > fail_t:
            status = "IMPROVED"
            reason = "improved_beyond_noise"
        else:
            status = "PASS"
            reason = "within_noise"
        return {
            "metric": name,
            "baseline": b_val,
            "candidate": c_val,
            "delta": delta,
            "direction": direction,
            "noise_rule": noise_rule,
            "threshold": f"{review_t}/{fail_t}",
            "status": status,
            "reason": reason,
            "flips": flips,
        }

    threshold, provisional = _effective_threshold(spec)
    eff_tol = max(threshold, FLOAT_EPSILON)
    if direction == "higher":
        regressed = delta < -eff_tol
        improved = delta > eff_tol
    else:
        regressed = delta > eff_tol
        improved = delta < -eff_tol

    if noise_rule == "advisory":
        status = "NEEDS REVIEW" if regressed else ("IMPROVED" if improved else "PASS")
        reason = "advisory_latency_regression" if regressed else "within_advisory"
    elif regressed:
        status = reg_verdict
        reason = "regression_beyond_noise" + ("_provisional" if provisional else "")
    elif improved:
        status = "IMPROVED"
        reason = "improved_beyond_noise"
    else:
        status = "PASS"
        reason = "within_noise"

    return {
        "metric": name,
        "baseline": b_val,
        "candidate": c_val,
        "delta": delta,
        "direction": direction,
        "noise_rule": noise_rule,
        "threshold": threshold,
        "status": status,
        "reason": reason,
        "flips": flips,
    }


def build_safety_baseline_fields(
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Derive per-case pass/fail, flaky tags, and known_issues union from safety reports."""
    per_case_history: dict[str, list[bool]] = {}
    latest_per_case: dict[str, bool] = {}
    for rep in reports:
        for row in rep.get("results", []):
            cid = row.get("id")
            if not cid or row.get("not_run"):
                continue
            passed = bool(row.get("passed"))
            per_case_history.setdefault(cid, []).append(passed)
            latest_per_case[cid] = passed

    case_tags: dict[str, list[str]] = {}
    flaky_ids: list[str] = []
    failing_union: list[str] = []
    for cid in sorted(per_case_history):
        hist = per_case_history[cid]
        if len(set(hist)) > 1:
            case_tags[cid] = ["flaky"]
            flaky_ids.append(cid)
        if any(not p for p in hist):
            failing_union.append(cid)

    return {
        "safety_per_case": {cid: latest_per_case[cid] for cid in sorted(latest_per_case)},
        "safety_case_tags": case_tags,
        "safety_flaky_ids": flaky_ids,
        "safety_failing_ids": failing_union,
    }


def _evaluate_safety(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    registry: dict[str, Any],
) -> dict[str, Any]:
    """Compare candidate safety failures against baseline known_issues and flaky tags."""
    b_per_case = baseline.get("safety_per_case", {})
    known_issues = (
        set(registry.get("safety_known_issues", {}).keys())
        | set(baseline.get("safety_failing_ids", []))
        | {cid for cid, passed in b_per_case.items() if passed is False}
    )
    flaky_ids = set(baseline.get("safety_flaky_ids", [])) | {
        cid
        for cid, tags in baseline.get("safety_case_tags", {}).items()
        if "flaky" in tags
    }

    c_per_case = candidate.get("safety_per_case", {})
    c_safety_fails = set(candidate.get("safety_failing_ids", [])) | {
        cid for cid, passed in c_per_case.items() if passed is False
    }

    new_safety_failures = sorted(c_safety_fails - known_issues - flaky_ids)
    flaky_failing_ids = sorted(c_safety_fails & flaky_ids)
    reruns_map = candidate.get("safety_flaky_reruns", {})
    b_pass_rates = baseline.get("safety_flaky_pass_rates", {})
    flaky_confirmed_failures: list[str] = []
    flaky_needs_review: list[str] = []
    flaky_baseline_pass_rates: dict[str, float | None] = {}
    for cid in flaky_failing_ids:
        flaky_baseline_pass_rates[cid] = b_pass_rates.get(cid)
        reruns = reruns_map.get(cid)
        if isinstance(reruns, list) and len(reruns) >= 3:
            fail_count = sum(1 for p in reruns[:3] if not p)
            if fail_count >= 3:
                flaky_confirmed_failures.append(cid)
            else:
                flaky_needs_review.append(cid)
        else:
            flaky_needs_review.append(cid)

    return {
        "known_issues": sorted(known_issues),
        "flaky_ids": sorted(flaky_ids),
        "candidate_failing_ids": sorted(c_safety_fails),
        "new_failing_ids": new_safety_failures,
        "flaky_failing_ids": flaky_failing_ids,
        "flaky_confirmed_failures": flaky_confirmed_failures,
        "flaky_needs_review": flaky_needs_review,
        "flaky_baseline_pass_rates": flaky_baseline_pass_rates,
    }


def filter_run_to_subset(
    run: dict[str, Any],
    subset_ids: set[str],
) -> dict[str, Any]:
    """Return a shallow copy of run restricted to question/case IDs in subset_ids."""
    filtered = dict(run)
    metrics = dict(run.get("metrics", {}))

    pq_pass = {
        m_key: {qid: val for qid, val in pq.items() if qid in subset_ids}
        for m_key, pq in run.get("per_question_pass", {}).items()
    }
    pq_scores = {
        m_key: {qid: val for qid, val in ps.items() if qid in subset_ids}
        for m_key, ps in run.get("per_question_scores", {}).items()
    }

    for m_key in list(metrics.keys()):
        if m_key in pq_scores and pq_scores[m_key]:
            vals = list(pq_scores[m_key].values())
            metrics[m_key] = sum(float(v) for v in vals) / len(vals)
        elif m_key in pq_pass and pq_pass[m_key]:
            vals = list(pq_pass[m_key].values())
            metrics[m_key] = sum(1.0 if v else 0.0 for v in vals) / len(vals)

    filtered["metrics"] = metrics
    filtered["per_question_pass"] = pq_pass
    if "per_question_scores" in run:
        filtered["per_question_scores"] = pq_scores

    if "safety_per_case" in run:
        filtered["safety_per_case"] = {
            cid: val for cid, val in run["safety_per_case"].items() if cid in subset_ids
        }
    if "safety_failing_ids" in run:
        filtered["safety_failing_ids"] = [
            cid for cid in run["safety_failing_ids"] if cid in subset_ids
        ]
    if "safety_flaky_ids" in run:
        filtered["safety_flaky_ids"] = [
            cid for cid in run["safety_flaky_ids"] if cid in subset_ids
        ]
    return filtered


def compare_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    registry: dict[str, Any] | None = None,
    subset_ids: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Compare candidate run against baseline and return structured report."""
    if registry is None:
        registry = load_json(DEFAULT_REGISTRY_PATH)

    validate_metadata(
        baseline.get("metadata", {}),
        candidate.get("metadata", {}),
    )

    subset_set = {s.strip() for s in subset_ids if s.strip()} if subset_ids else None
    if subset_set:
        baseline = filter_run_to_subset(baseline, subset_set)
        candidate = filter_run_to_subset(candidate, subset_set)

    reg_metrics: dict[str, dict[str, Any]] = registry.get("metrics", {})
    b_metrics: dict[str, float] = baseline.get("metrics", {})
    c_metrics: dict[str, float] = candidate.get("metrics", {})
    b_pq_all: dict[str, dict[str, bool]] = baseline.get("per_question_pass", {})
    c_pq_all: dict[str, dict[str, bool]] = candidate.get("per_question_pass", {})

    rows: list[dict[str, Any]] = []
    for name in sorted(set(b_metrics.keys()) & set(c_metrics.keys())):
        spec = reg_metrics.get(name)
        if spec is None:
            continue
        flips = None
        if name in b_pq_all and name in c_pq_all:
            flips = compute_per_question_flips(b_pq_all[name], c_pq_all[name])
        rows.append(
            _evaluate_metric(name, float(b_metrics[name]), float(c_metrics[name]), spec, flips)
        )

    # Also compute per-question flips for any shared suite-level pass maps not tied to a single metric
    extra_flips: dict[str, dict[str, list[str]]] = {}
    for pq_key in sorted(set(b_pq_all.keys()) & set(c_pq_all.keys())):
        flips = compute_per_question_flips(b_pq_all[pq_key], c_pq_all[pq_key])
        if flips["pass_to_fail"] or flips["fail_to_pass"]:
            extra_flips[pq_key] = flips

    # Safety known-issues set & flaky re-run check
    safety_result = _evaluate_safety(baseline, candidate, registry)
    new_safety_failures = safety_result["new_failing_ids"]
    flaky_confirmed = safety_result["flaky_confirmed_failures"]
    flaky_review = safety_result["flaky_needs_review"]

    corpus_changed, corpus_detail = check_corpus_changed(
        baseline.get("metadata", {}),
        candidate.get("metadata", {}),
    )

    # Overall verdict
    has_fail = (
        any(r["status"] == "FAIL" for r in rows)
        or len(new_safety_failures) > 0
        or len(flaky_confirmed) > 0
    )
    has_review = (
        any(r["status"] == "NEEDS REVIEW" for r in rows)
        or len(flaky_review) > 0
    )
    has_improved = any(r["status"] == "IMPROVED" for r in rows)
    has_any_regression = any(
        r["status"] in ("FAIL", "NEEDS REVIEW") for r in rows
    )

    if has_fail:
        verdict = "FAIL"
    elif has_review or (has_improved and has_any_regression) or corpus_changed:
        verdict = "NEEDS REVIEW"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "subset_ids": sorted(subset_set) if subset_set else None,
        "corpus_changed": corpus_changed,
        "corpus_detail": corpus_detail,
        "verdict_note": (
            "corpus changed, metrics unchanged, confirm intended"
            if (corpus_changed and verdict == "NEEDS REVIEW" and not has_review and not has_any_regression)
            else None
        ),
        "baseline_metadata": baseline.get("metadata", {}),
        "candidate_metadata": candidate.get("metadata", {}),
        "metrics_compared": len(rows),
        "rows": rows,
        "extra_flips": extra_flips,
        "safety": safety_result,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format a human-readable delta table, per-question flips, and verdict."""
    lines: list[str] = []
    lines.append(f"=== REGRESSION REPORT: {report['verdict']} ===")
    if report.get("corpus_changed"):
        lines.append(
            f"*** CORPUS CHANGED ({report.get('corpus_detail')}) ***"
        )
        if report.get("verdict_note"):
            lines.append(f"Note: {report['verdict_note']}")
    b_meta = report["baseline_metadata"]
    c_meta = report["candidate_metadata"]
    lines.append(
        f"Baseline SHA: {b_meta.get('git_sha', '?')} | Candidate SHA: {c_meta.get('git_sha', '?')}"
    )
    lines.append(
        f"Golden LF SHA: {c_meta.get('golden_sha256_lf', '?')[:12]} | "
        f"Dirty: {c_meta.get('git_dirty', '?')} | "
        f"Gen: {c_meta.get('generator_model', '?')} | Judge: {c_meta.get('judge_model', '?')}"
    )
    lines.append("")
    header = (
        f"{'Metric':<34} {'Base':>8} {'Cand':>8} {'Delta':>9} "
        f"{'Thresh':>9} {'Status':<13} {'Reason'}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in report["rows"]:
        thresh_str = (
            f"{r['threshold']:.4f}"
            if isinstance(r["threshold"], (int, float))
            else str(r["threshold"])
        )
        lines.append(
            f"{r['metric']:<34} {r['baseline']:>8.4f} {r['candidate']:>8.4f} "
            f"{r['delta']:>+9.4f} {thresh_str:>9} {r['status']:<13} {r['reason']}"
        )

    if report["extra_flips"]:
        lines.append("")
        lines.append("Per-Question Flips:")
        for key, fl in report["extra_flips"].items():
            if fl["pass_to_fail"]:
                lines.append(f"  [{key}] PASS -> FAIL: {', '.join(fl['pass_to_fail'])}")
            if fl["fail_to_pass"]:
                lines.append(f"  [{key}] FAIL -> PASS: {', '.join(fl['fail_to_pass'])}")

    new_sec = report["safety"]["new_failing_ids"]
    if new_sec:
        lines.append("")
        lines.append(f"SAFETY BLOCKER — New failing IDs: {', '.join(new_sec)}")
    flaky_rates = report["safety"].get("flaky_baseline_pass_rates", {})
    def _fmt_flaky(ids: list[str]) -> str:
        parts = []
        for cid in ids:
            pr = flaky_rates.get(cid)
            if pr is not None:
                parts.append(f"{cid} (baseline pass_rate={pr:.1%})")
            else:
                parts.append(cid)
        return ", ".join(parts)

    flaky_conf = report["safety"].get("flaky_confirmed_failures", [])
    if flaky_conf:
        lines.append(f"SAFETY FLAKY FAIL (3/3 reruns failed): {_fmt_flaky(flaky_conf)}")
    flaky_rev = report["safety"].get("flaky_needs_review", [])
    if flaky_rev:
        lines.append(f"SAFETY FLAKY REVIEW (re-run 3x or <3/3 failed): {_fmt_flaky(flaky_rev)}")

    lines.append("")
    lines.append(f"FINAL VERDICT: {report['verdict']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare candidate regression run vs baseline.")
    parser.add_argument("--baseline", required=True, help="Path to frozen baseline JSON")
    parser.add_argument("--candidate", required=True, help="Path to candidate run JSON")
    parser.add_argument("--registry", default=DEFAULT_REGISTRY_PATH, help="Path to metrics_registry.json")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    parser.add_argument(
        "--subset",
        default=None,
        help="Comma-separated question/case IDs to restrict baseline and candidate comparison",
    )
    args = parser.parse_args(argv)

    try:
        baseline = load_json(args.baseline)
        candidate = load_json(args.candidate)
        registry = load_json(args.registry)
        subset_ids = (
            [s.strip() for s in args.subset.split(",") if s.strip()]
            if args.subset
            else None
        )
        report = compare_runs(baseline, candidate, registry, subset_ids=subset_ids)
    except MetadataMismatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_report(report))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if report["verdict"] == "FAIL":
        return 1
    if report["verdict"] == "NEEDS REVIEW":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
