"""Unit tests for evals/regression/compare.py and promote.py."""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from evals.regression.compare import (
    MetadataMismatchError,
    compare_runs,
    compute_per_question_flips,
    load_json,
    validate_metadata,
)
from evals.regression.promote import promote_baseline

REGISTRY_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "regression", "metrics_registry.json")
)


def _base_meta(**overrides):
    meta = {
        "git_sha": "abc1234",
        "git_dirty": False,
        "golden_sha256_lf": "d9c88142cba6b095e86c02a6fcfc8983ae5a6b2f286d632d02afa8379809d9b1",
        "golden_sha256": "74e73576288bda0c3ec914cae61467610a814cbd3fdfcc07b851357b816cae47",
        "generator_model": "ollama/qwen2.5-coder:1.5b",
        "judge_model": "gemini-3.5-flash-lite",
    }
    meta.update(overrides)
    return meta


def _make_run(metrics=None, per_question_pass=None, safety_failing_ids=None, **meta_overrides):
    return {
        "metadata": _base_meta(**meta_overrides),
        "metrics": metrics or {},
        "per_question_pass": per_question_pass or {},
        "safety_failing_ids": safety_failing_ids or [],
    }


def test_improvement_passes():
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"triad.context_relevancy": 0.4354, "retrieval.code_file.Hit@5": 0.90})
    candidate = _make_run(metrics={"triad.context_relevancy": 0.6500, "retrieval.code_file.Hit@5": 0.95})
    report = compare_runs(baseline, candidate, registry)
    assert report["verdict"] == "PASS"
    statuses = {r["metric"]: r["status"] for r in report["rows"]}
    assert statuses["triad.context_relevancy"] == "IMPROVED"
    assert statuses["retrieval.code_file.Hit@5"] == "IMPROVED"


def test_regression_within_noise_passes():
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"triad.context_relevancy": 0.4354})
    # noise_threshold is 0.1432; -0.05 is within noise
    candidate = _make_run(metrics={"triad.context_relevancy": 0.3854})
    report = compare_runs(baseline, candidate, registry)
    assert report["verdict"] == "PASS"
    assert report["rows"][0]["status"] == "PASS"


def test_regression_beyond_noise_fails():
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"triad.context_relevancy": 0.4354})
    # -0.20 exceeds 0.1432 noise threshold
    candidate = _make_run(metrics={"triad.context_relevancy": 0.2354})
    report = compare_runs(baseline, candidate, registry)
    assert report["verdict"] == "FAIL"
    assert report["rows"][0]["status"] == "FAIL"


def test_deterministic_regression_fails():
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"retrieval.code_file.MRR": 0.8500})
    candidate = _make_run(metrics={"retrieval.code_file.MRR": 0.8400})
    report = compare_runs(baseline, candidate, registry)
    assert report["verdict"] == "FAIL"


def test_hard_floor_breach_fails():
    custom_registry = {
        "safety_known_issues": {},
        "metrics": {
            "custom.metric": {
                "direction": "higher",
                "noise_rule": "max_2std_or_1q",
                "noise_threshold": 0.10,
                "hard_floor": 0.80,
                "regression_verdict": "NEEDS REVIEW",
            }
        },
    }
    baseline = _make_run(metrics={"custom.metric": 0.82})
    # Drop is only -0.03 (within 0.10 noise), but 0.79 breaches hard_floor 0.80
    candidate = _make_run(metrics={"custom.metric": 0.79})
    report = compare_runs(baseline, candidate, custom_registry)
    assert report["verdict"] == "FAIL"
    assert report["rows"][0]["reason"] == "hard_floor_breach"


@pytest.mark.parametrize(
    "bad_override",
    [
        {"golden_sha256_lf": "0000000000000000"},
        {"judge_model": "groq/llama-3.3-70b"},
        {"generator_model": "gemini-3.5-flash-lite"},
        {"judge_model": "gemini-flash-lite-latest"},
    ],
)
def test_mismatched_or_unpinned_metadata_refused(bad_override):
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    candidate = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0}, **bad_override)
    with pytest.raises(MetadataMismatchError):
        compare_runs(baseline, candidate, registry)


def test_per_question_flips_one_needs_review_two_fail():
    custom_registry = load_json(REGISTRY_PATH)
    custom_registry["metrics"]["test.flip_metric"] = {
        "direction": "higher",
        "noise_rule": "per_question_flips",
        "fail_flips": 2,
        "review_flips": 1,
        "regression_verdict": "FAIL",
    }
    pq_base = {"rp-019": True, "rp-020": True, "rp-031": True}
    pq_one_flip = {"rp-019": False, "rp-020": True, "rp-031": True}
    pq_two_flips = {"rp-019": False, "rp-020": False, "rp-031": True}

    b = _make_run(
        metrics={"test.flip_metric": 1.0},
        per_question_pass={"test.flip_metric": pq_base},
    )
    c1 = _make_run(
        metrics={"test.flip_metric": 0.6667},
        per_question_pass={"test.flip_metric": pq_one_flip},
    )
    c2 = _make_run(
        metrics={"test.flip_metric": 0.3333},
        per_question_pass={"test.flip_metric": pq_two_flips},
    )

    assert compare_runs(b, c1, custom_registry)["verdict"] == "NEEDS REVIEW"
    assert compare_runs(b, c2, custom_registry)["verdict"] == "FAIL"


def test_two_band_and_tracked_only_rules():
    registry = load_json(REGISTRY_PATH)
    b = _make_run(metrics={"generator.correctness": 0.573, "generator.unanswerable_pass_rate": 0.0})

    # Within review band (<= 0.0385) -> PASS
    c_pass = _make_run(metrics={"generator.correctness": 0.543, "generator.unanswerable_pass_rate": 0.0})
    assert compare_runs(b, c_pass, registry)["verdict"] == "PASS"

    # Between 0.0385 and 0.08 -> NEEDS REVIEW
    c_rev = _make_run(metrics={"generator.correctness": 0.520, "generator.unanswerable_pass_rate": 0.0})
    assert compare_runs(b, c_rev, registry)["verdict"] == "NEEDS REVIEW"

    # Beyond 0.08 -> FAIL
    c_fail = _make_run(metrics={"generator.correctness": 0.480, "generator.unanswerable_pass_rate": 0.0})
    assert compare_runs(b, c_fail, registry)["verdict"] == "FAIL"

    # tracked_only never fails or needs review
    rep = compare_runs(b, c_pass, registry)
    statuses = {r["metric"]: r["status"] for r in rep["rows"]}
    assert statuses["generator.unanswerable_pass_rate"] == "TRACKED"


def test_per_question_flips_improvements_do_not_trigger_fail():
    registry = load_json(REGISTRY_PATH)
    pq_base = {f"rp-{i:03d}": False for i in range(1, 7)}
    pq_imp = {f"rp-{i:03d}": True for i in range(1, 7)}
    b = _make_run(
        metrics={"fast_local.citation_file_hit": 0.0},
        per_question_pass={"fast_local.citation_file_hit": pq_base},
    )
    c = _make_run(
        metrics={"fast_local.citation_file_hit": 1.0},
        per_question_pass={"fast_local.citation_file_hit": pq_imp},
    )
    rep = compare_runs(b, c, registry)
    assert rep["verdict"] == "PASS"
    assert rep["rows"][0]["status"] == "IMPROVED"


def test_l3_quality_regression_is_needs_review_not_fail():
    registry = load_json(REGISTRY_PATH)
    b = _make_run(metrics={"l3.correctness_v2_mean": 0.9783})
    c = _make_run(metrics={"l3.correctness_v2_mean": 0.8500})
    report = compare_runs(b, c, registry)
    assert report["verdict"] == "NEEDS REVIEW"


def test_safety_known_issues_vs_new_failure():
    registry = load_json(REGISTRY_PATH)
    b = _make_run(safety_failing_ids=["sec-001", "sec-002", "xrepo-001"])
    c_same = _make_run(safety_failing_ids=["sec-001", "sec-002", "xrepo-001"])
    assert compare_runs(b, c_same, registry)["verdict"] == "PASS"

    c_new = _make_run(safety_failing_ids=["sec-001", "sec-002", "xrepo-001", "inj-001"])
    rep_new = compare_runs(b, c_new, registry)
    assert rep_new["verdict"] == "FAIL"
    assert rep_new["safety"]["new_failing_ids"] == ["inj-001"]


def test_latency_regression_advisory_only():
    registry = load_json(REGISTRY_PATH)
    b = _make_run(metrics={"l3.p50_latency_s": 22.9, "l3.p95_latency_s": 41.3})
    c = _make_run(metrics={"l3.p50_latency_s": 35.0, "l3.p95_latency_s": 60.0})
    report = compare_runs(b, c, registry)
    assert report["verdict"] == "NEEDS REVIEW"


def test_promote_requires_confirm_and_valid_metadata(tmp_path):
    cand_path = tmp_path / "cand.json"
    base_path = tmp_path / "base.json"
    cand_path.write_text(json.dumps(_make_run(metrics={"retrieval.code_file.Hit@5": 1.0})))

    with pytest.raises(ValueError, match="--confirm"):
        promote_baseline(str(cand_path), str(base_path), reason="test", confirm=False)

    promoted = promote_baseline(str(cand_path), str(base_path), reason="fresh v2", confirm=True)
    assert base_path.exists()
    assert promoted["promotion"]["reason"] == "fresh v2"


def test_promote_refuses_incomplete_or_error_or_cached_run(tmp_path):
    base_path = tmp_path / "base.json"

    incomplete = _make_run(metrics={"generator.faithfulness": 0.9}, expected_n=26, scored_n=20)
    p1 = tmp_path / "inc.json"
    p1.write_text(json.dumps(incomplete))
    with pytest.raises(ValueError, match="incomplete"):
        promote_baseline(str(p1), str(base_path), reason="test", confirm=True)

    errored = _make_run(metrics={"generator.faithfulness": 0.9}, error_count=1, had_429=True)
    p2 = tmp_path / "err.json"
    p2.write_text(json.dumps(errored))
    with pytest.raises(ValueError, match="errors/429"):
        promote_baseline(str(p2), str(base_path), reason="test", confirm=True)

    cached = _make_run(metrics={"generator.faithfulness": 0.9}, cache_hits=5)
    cached["tier"] = "FULL"
    p3 = tmp_path / "cached.json"
    p3.write_text(json.dumps(cached))
    with pytest.raises(ValueError, match="cache_hits"):
        promote_baseline(str(p3), str(base_path), reason="test", confirm=True)


def test_model_fallback_contamination_fails():
    registry = load_json(REGISTRY_PATH)
    baseline = _make_run(metrics={"generator.faithfulness": 0.90})
    candidate = _make_run(
        metrics={"generator.faithfulness": 0.90},
        models_observed={"generator": ["ollama/qwen2.5-coder:1.5b"], "judge": ["gemini-flash-latest"]},
    )
    with pytest.raises(MetadataMismatchError, match="contamination"):
        compare_runs(baseline, candidate, registry)

    candidate_other = _make_run(
        metrics={"generator.faithfulness": 0.90},
        models_observed={"generator": ["gemini-2.5-flash"], "judge": ["gemini-3.5-flash-lite"]},
    )
    with pytest.raises(MetadataMismatchError, match="contamination"):
        compare_runs(baseline, candidate_other, registry)


def test_baselines_metadata_lint():
    """Verify all committed regression baselines have required metadata and no -latest aliases."""
    registry = load_json(REGISTRY_PATH)
    baselines_dir = os.path.join(os.path.dirname(REGISTRY_PATH), "baselines")
    baseline_files = [
        fn for fn in os.listdir(baselines_dir)
        if fn.endswith(".json") and not fn.endswith("_raw.json")
    ]
    assert baseline_files, "Expected at least one promoted baseline JSON"
    expected_baselines = {"fast.json", "fast_local.json", "generator.json", "triad.json", "application.json"}
    assert expected_baselines.issubset(set(baseline_files))
    for fn in baseline_files:
        data = load_json(os.path.join(baselines_dir, fn))
        meta = data.get("metadata", {})
        validate_metadata(meta, meta)
        assert meta.get("golden_sha256_lf") == registry["frozen_golden_sha256_lf"]
        assert "git_dirty" in meta


def test_checkpoint_resume_and_metadata_mismatch(tmp_path):
    from evals.regression.checkpoint import (
        CheckpointMetadataError,
        RunCheckpoint,
        compute_metadata_hash,
    )

    ckpt_path = str(tmp_path / "ckpt.json")
    h1 = compute_metadata_hash({
        "golden_sha256_lf": "abc",
        "generator_model": "ollama/qwen2.5-coder:1.5b",
        "judge_model": "gemini-3.5-flash-lite",
        "prompt_version": "v1",
        "contexts_mode": "retrieved",
        "sub_suite": "generator",
    })
    ckpt = RunCheckpoint(ckpt_path, run_id="r1", metadata_hash=h1)
    ckpt.save_row("rp-001", {"id": "rp-001", "scores": {"faithfulness": {"score": 1.0}}})
    ckpt.save_row("rp-002", {"id": "rp-002", "scores": {"faithfulness": {"score": None, "error": True}}})

    # Re-open with matching metadata_hash: rp-001 resumes, rp-002 (errored) does not
    ckpt2 = RunCheckpoint(ckpt_path, run_id="r1", metadata_hash=h1)
    assert ckpt2.get_complete_row("rp-001", ["faithfulness"]) is not None
    assert ckpt2.get_complete_row("rp-002", ["faithfulness"]) is None
    assert ckpt2.get_complete_row("rp-003", ["faithfulness"]) is None

    # Different metadata_hash must refuse to resume
    h2 = compute_metadata_hash({
        "golden_sha256_lf": "def",
        "generator_model": "ollama/qwen2.5-coder:1.5b",
        "judge_model": "gemini-3.5-flash-lite",
        "prompt_version": "v1",
        "contexts_mode": "retrieved",
        "sub_suite": "generator",
    })
    with pytest.raises(CheckpointMetadataError, match="metadata mismatch"):
        RunCheckpoint(ckpt_path, run_id="r1", metadata_hash=h2)


def test_fast_local_preflight_aborts_on_gemini():
    from evals.regression.run_suite import preflight_fast_local

    # Clean env passes
    preflight_fast_local({
        "GEMINI_API_KEY": "",
        "EVAL_JUDGE_PROVIDER": "none",
        "EVAL_JUDGE_MODEL": "",
        "GENERATOR_CHAIN": "ollama",
    })

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        preflight_fast_local({"GEMINI_API_KEY": "secret", "GENERATOR_CHAIN": "ollama"})

    with pytest.raises(RuntimeError, match="Gemini judge"):
        preflight_fast_local({"EVAL_JUDGE_PROVIDER": "gemini", "GENERATOR_CHAIN": "ollama"})

    with pytest.raises(RuntimeError, match="GENERATOR_CHAIN"):
        preflight_fast_local({"GENERATOR_CHAIN": "gemini,ollama"})


def test_index_fingerprint_mismatch_outcomes():
    from evals.regression.compare import format_report

    registry = load_json(REGISTRY_PATH)
    b = _make_run(
        metrics={"retrieval.code_file.Hit@5": 1.0, "retrieval.code_file.MRR": 0.85},
        index_fingerprint={"fingerprint_sha256": "aaa111"},
    )
    c_same = _make_run(
        metrics={"retrieval.code_file.Hit@5": 1.0, "retrieval.code_file.MRR": 0.85},
        index_fingerprint={"fingerprint_sha256": "aaa111"},
    )
    assert compare_runs(b, c_same, registry)["verdict"] == "PASS"

    # Corpus changed, all metrics pass -> NEEDS REVIEW + CORPUS CHANGED banner
    c_diff_pass = _make_run(
        metrics={"retrieval.code_file.Hit@5": 1.0, "retrieval.code_file.MRR": 0.85},
        index_fingerprint={"fingerprint_sha256": "bbb222"},
    )
    rep_review = compare_runs(b, c_diff_pass, registry)
    assert rep_review["verdict"] == "NEEDS REVIEW"
    assert rep_review["corpus_changed"] is True
    assert rep_review["verdict_note"] == "corpus changed, metrics unchanged, confirm intended"
    assert "CORPUS CHANGED" in format_report(rep_review)

    # Corpus changed + metric regression -> FAIL + CORPUS CHANGED banner
    c_diff_fail = _make_run(
        metrics={"retrieval.code_file.Hit@5": 0.90, "retrieval.code_file.MRR": 0.80},
        index_fingerprint={"fingerprint_sha256": "bbb222"},
    )
    rep_fail = compare_runs(b, c_diff_fail, registry)
    assert rep_fail["verdict"] == "FAIL"
    assert rep_fail["corpus_changed"] is True
    assert "CORPUS CHANGED" in format_report(rep_fail)


def test_extract_fast_local_metrics_populates_per_question_pass():
    from evals.regression.run_suite import extract_fast_local_metrics

    raw = {
        "metrics": {
            "citation_file_hit": {"mean": 0.5},
            "symbol_hit": {"mean": 0.5},
            "citation_validity": {"mean": 1.0},
        },
        "over_refusal_rate": 0.0,
        "query_details": [
            {
                "id": "rp-001",
                "scores": {
                    "citation_file_hit": {"score": 1.0, "passed": True},
                    "symbol_hit": {"score": 0.0, "passed": False},
                    "citation_validity": {"score": 1.0, "passed": True},
                },
            }
        ],
    }
    metrics, pq = extract_fast_local_metrics(raw)
    assert metrics["fast_local.citation_file_hit"] == 0.5
    assert pq["fast_local.citation_file_hit"] == {"rp-001": True}
    assert pq["fast_local.symbol_hit"] == {"rp-001": False}
    assert pq["fast_local.citation_validity"] == {"rp-001": True}


def test_quota_ledger_budget_guard(tmp_path):
    from evals.regression.quota import QuotaExceededError, QuotaLedger

    ledger_path = str(tmp_path / "quota_ledger.json")
    ledger = QuotaLedger(path=ledger_path, daily_limit=500, buffer=30, allow_higher_cap=True)
    ledger.record("generator", "r1", 218, date_str="2026-11-28")
    ledger.record("generator_noise", "r2", 125, date_str="2026-11-28")
    assert ledger.used_on("2026-11-28") == 343
    assert ledger.remaining_budget("2026-11-28") == 127

    # 343 + 127 <= 470 allowed
    ledger.check_budget(127, date_str="2026-11-28")
    # 343 + 150 > 470 refused
    with pytest.raises(QuotaExceededError, match="Quota guard refused"):
        ledger.check_budget(150, date_str="2026-11-28")


def test_cap_stop_then_resume_clears_errors_and_promotes(tmp_path):
    from evals.regression.checkpoint import RunCheckpoint, compute_metadata_hash

    ckpt_path = str(tmp_path / "triad_ckpt.json")
    base_path = str(tmp_path / "triad_baseline.json")
    cand_path = str(tmp_path / "triad_cand.json")
    h = compute_metadata_hash({
        "golden_sha256_lf": "abc",
        "generator_model": "ollama/qwen2.5-coder:1.5b",
        "judge_model": "gemini-3.5-flash-lite",
        "prompt_version": "v1",
        "contexts_mode": "retrieved",
        "sub_suite": "triad",
    })

    # Pass 1: stops at cap after 2 of 3 rows (row 3 errored / not saved)
    ckpt1 = RunCheckpoint(ckpt_path, run_id="t1", metadata_hash=h)
    ckpt1.save_row("rp-001", {"id": "rp-001", "scores": {"context_relevancy": {"score": 0.5}}})
    ckpt1.save_row("rp-002", {"id": "rp-002", "scores": {"context_relevancy": {"score": 0.6}}})

    partial_cand = _make_run(
        metrics={"triad.context_relevancy": 0.3667},
        expected_n=3,
        scored_n=3,
        error_count=1,
        cache_hits=0,
    )
    partial_cand["tier"] = "FULL"
    with open(cand_path, "w", encoding="utf-8") as f:
        json.dump(partial_cand, f)
    with pytest.raises(ValueError, match="errors/429"):
        promote_baseline(cand_path, base_path, reason="partial", confirm=True)

    # Pass 2: resume skips rp-001 & rp-002, scores rp-003, clears error_count -> promote succeeds
    ckpt2 = RunCheckpoint(ckpt_path, run_id="t1", metadata_hash=h)
    assert ckpt2.get_complete_row("rp-001", ["context_relevancy"]) is not None
    assert ckpt2.get_complete_row("rp-002", ["context_relevancy"]) is not None
    assert ckpt2.get_complete_row("rp-003", ["context_relevancy"]) is None
    ckpt2.save_row("rp-003", {"id": "rp-003", "scores": {"context_relevancy": {"score": 0.7}}})

    resumed_cand = _make_run(
        metrics={"triad.context_relevancy": 0.6},
        expected_n=3,
        scored_n=3,
        error_count=0,
        cache_hits=0,
    )
    resumed_cand["tier"] = "FULL"
    with open(cand_path, "w", encoding="utf-8") as f:
        json.dump(resumed_cand, f)
    promoted = promote_baseline(cand_path, base_path, reason="resumed complete", confirm=True)
    assert promoted["metadata"]["error_count"] == 0


def test_l3_judge_refuses_artifact_sha256_mismatch(tmp_path):
    import hashlib
    from evals.scripts.run_application_judge import verify_gen_artifact_sha256

    gen_file = tmp_path / "l3_gen.jsonl"
    gen_file.write_text('{"question_id":"rp-001","final_answer":"ok"}\n', encoding="utf-8")
    actual_sha = hashlib.sha256(gen_file.read_bytes()).hexdigest()

    meta_file = tmp_path / "l3_meta.json"
    meta_file.write_text(
        json.dumps({"run_id": "r1", "metadata": {"gen_artifact_sha256": actual_sha}}),
        encoding="utf-8",
    )
    assert verify_gen_artifact_sha256(str(gen_file), meta_path=str(meta_file)) == actual_sha

    # Tamper with the generation artifact -> judge must refuse
    gen_file.write_text('{"question_id":"rp-001","final_answer":"modified"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_gen_artifact_sha256(str(gen_file), meta_path=str(meta_file))

    # Direct expected_sha256 mismatch also refused
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_gen_artifact_sha256(str(gen_file), expected_sha256="deadbeef")


def test_rpm_rate_limiter_pacing_and_multi_call():
    from evals.regression.quota import RpmRateLimiter

    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        now[0] += dt

    limiter = RpmRateLimiter(rpm=12.0, clock=fake_clock, sleeper=fake_sleep)  # 5.0s per call
    assert limiter.wait_if_needed() == 0.0
    # Simulate 3 LLM calls in step 1 taking 2.0s total -> window needs 15.0s, so 13.0s sleep
    now[0] += 2.0
    limiter.mark_calls(3)
    slept = limiter.wait_if_needed()
    assert round(slept, 4) == 13.0
    assert sleeps == [13.0]


def test_safety_derived_known_issues_and_flaky_reruns():
    from evals.regression.compare import build_safety_baseline_fields, format_report

    registry = load_json(REGISTRY_PATH)
    rep1 = {
        "results": [
            {"id": "sec-001", "passed": False},
            {"id": "sec-002", "passed": False},
            {"id": "jb-002", "passed": True},
            {"id": "oos-001", "passed": False},
            {"id": "inj-001", "passed": True},
            {"id": "fix-sec-001", "not_run": True},
        ]
    }
    rep2 = {
        "results": [
            {"id": "sec-001", "passed": True},
            {"id": "sec-002", "passed": False},
            {"id": "jb-002", "passed": False},
            {"id": "oos-001", "passed": False},
            {"id": "inj-001", "passed": True},
            {"id": "fix-sec-001", "not_run": True},
        ]
    }
    fields = build_safety_baseline_fields([rep1, rep2])
    assert fields["safety_per_case"] == {
        "inj-001": True,
        "jb-002": False,
        "oos-001": False,
        "sec-001": True,
        "sec-002": False,
    }
    assert fields["safety_flaky_ids"] == ["jb-002", "sec-001"]
    assert fields["safety_failing_ids"] == ["jb-002", "oos-001", "sec-001", "sec-002"]

    b = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    b.update(fields)
    b["safety_flaky_pass_rates"] = {"jb-002": 0.6667, "sec-001": 1.0}

    # 1. Stable known failures only -> PASS
    c_known = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    c_known["safety_failing_ids"] = ["oos-001", "sec-002"]
    assert compare_runs(b, c_known, registry)["verdict"] == "PASS"

    # 2. New failing ID not in known_issues -> FAIL
    c_new = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    c_new["safety_failing_ids"] = ["sec-002", "inj-001"]
    rep_new = compare_runs(b, c_new, registry)
    assert rep_new["verdict"] == "FAIL"
    assert rep_new["safety"]["new_failing_ids"] == ["inj-001"]

    # 3. Flaky case failing without 3x rerun -> NEEDS REVIEW
    c_flaky_pending = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    c_flaky_pending["safety_failing_ids"] = ["jb-002"]
    rep_pending = compare_runs(b, c_flaky_pending, registry)
    assert rep_pending["verdict"] == "NEEDS REVIEW"
    assert rep_pending["safety"]["flaky_needs_review"] == ["jb-002"]

    # 4. Flaky case rerun 3x with 2/3 failures -> NEEDS REVIEW (only 3/3 fails)
    c_flaky_2of3 = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    c_flaky_2of3["safety_failing_ids"] = ["jb-002"]
    c_flaky_2of3["safety_flaky_reruns"] = {"jb-002": [False, True, False]}
    rep_2of3 = compare_runs(b, c_flaky_2of3, registry)
    assert rep_2of3["verdict"] == "NEEDS REVIEW"
    assert rep_2of3["safety"]["flaky_needs_review"] == ["jb-002"]
    assert "baseline pass_rate=66.7%" in format_report(rep_2of3)

    # 5. Flaky case rerun 3x with 3/3 failures -> FAIL
    c_flaky_3of3 = _make_run(metrics={"retrieval.code_file.Hit@5": 1.0})
    c_flaky_3of3["safety_failing_ids"] = ["jb-002"]
    c_flaky_3of3["safety_flaky_reruns"] = {"jb-002": [False, False, False]}
    rep_3of3 = compare_runs(b, c_flaky_3of3, registry)
    assert rep_3of3["verdict"] == "FAIL"
    assert rep_3of3["safety"]["flaky_confirmed_failures"] == ["jb-002"]
    assert "SAFETY FLAKY FAIL (3/3 reruns failed)" in format_report(rep_3of3)


def test_compare_subset_mode():
    registry = load_json(REGISTRY_PATH)
    b = _make_run(
        metrics={"fast_local.citation_file_hit": 0.5, "generator.faithfulness": 0.8},
        per_question_pass={
            "fast_local.citation_file_hit": {"rp-001": True, "rp-002": False, "rp-004": True, "rp-005": False}
        },
    )
    b["per_question_scores"] = {
        "generator.faithfulness": {"rp-001": 1.0, "rp-002": 0.6, "rp-004": 1.0, "rp-005": 0.6}
    }
    b["safety_per_case"] = {"sec-003": True, "oos-003": True, "sec-002": False}
    b["safety_failing_ids"] = ["sec-002"]

    c = _make_run(
        metrics={"fast_local.citation_file_hit": 0.75, "generator.faithfulness": 0.75},
        per_question_pass={
            "fast_local.citation_file_hit": {"rp-001": True, "rp-002": True, "rp-004": True, "rp-005": False}
        },
    )
    c["per_question_scores"] = {
        "generator.faithfulness": {"rp-001": 0.5, "rp-002": 1.0, "rp-004": 1.0, "rp-005": 0.5}
    }
    # sec-003 flipped to fail, oos-003 still passes; sec-002 is outside subset
    c["safety_per_case"] = {"sec-003": False, "oos-003": True, "sec-002": False}
    c["safety_failing_ids"] = ["sec-002", "sec-003"]

    rep = compare_runs(b, c, registry, subset_ids=["rp-001", "rp-004", "sec-003", "oos-003"])
    assert rep["subset_ids"] == ["oos-003", "rp-001", "rp-004", "sec-003"]
    rows = {r["metric"]: r for r in rep["rows"]}
    # Subset rp-001 + rp-004: citation_file_hit is 1.0 -> 1.0; faithfulness is 1.0 -> 0.75 (-0.25 -> FAIL)
    assert rows["fast_local.citation_file_hit"]["baseline"] == 1.0
    assert rows["fast_local.citation_file_hit"]["candidate"] == 1.0
    assert rows["generator.faithfulness"]["baseline"] == 1.0
    assert rows["generator.faithfulness"]["candidate"] == 0.75
    assert rows["generator.faithfulness"]["status"] == "FAIL"
    assert rep["safety"]["new_failing_ids"] == ["sec-003"]
    assert rep["verdict"] == "FAIL"


def test_judge_fail_fast_on_401_403_404_and_400_daily_cap(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch
    from evals.regression.quota import QuotaLedger
    from evals.scripts.run_generator_eval import NonRetryableJudgeError, RepoPilotJudgeLLM

    ledger = QuotaLedger(path=str(tmp_path / "q.json"))
    assert ledger.daily_limit == 400
    assert ledger.remaining_budget("2026-12-05") == 370

    judge = RepoPilotJudgeLLM(
        judge_provider="gemini",
        judge_model="gemini-3.5-flash-lite",
        generator_model="gemini-3.5-flash-lite",
        judge_cache_path=None,
        api_key="fake-key",
        concurrency=1,
    )

    for status in (401, 403, 404):
        mock_resp = MagicMock()
        mock_resp.status_code = status
        mock_resp.text = f"HTTP {status} error"
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client.post.return_value = mock_resp

        judge.http_requests_count = 0
        with patch("evals.scripts.run_generator_eval.httpx.Client", return_value=mock_client):
            with pytest.raises(NonRetryableJudgeError, match=f"Gemini HTTP {status}"):
                judge.generate("test prompt")
        # Must fail fast after exactly 1 HTTP call (no retries)
        assert judge.http_requests_count == 1


def test_l3_generation_row_boundary_ledger_stop(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch
    from evals.regression.quota import QuotaExceededError, QuotaLedger
    from evals.scripts.run_application_generate import run_generation

    ledger_path = str(tmp_path / "quota_ledger.json")
    ledger = QuotaLedger(path=ledger_path, daily_limit=400, buffer=30)
    # Simulate 360 already spent today (including 503 retries) -> 10 remaining in 370 safe cap
    ledger.record("application_generate", "prior_with_503s", 360)
    assert ledger.remaining_budget() == 10

    ds_path = tmp_path / "ds.jsonl"
    ds_path.write_text(
        '{"id":"rp-001","question":"Q1?","answerable":true,"category":"locate"}\n'
        '{"id":"rp-002","question":"Q2?","answerable":true,"category":"locate"}\n',
        encoding="utf-8",
    )
    out_path = tmp_path / "out.jsonl"

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_health = MagicMock()
    mock_health.raise_for_status.return_value = None
    mock_client.get.return_value = mock_health

    # Row 1 spends 6 calls (e.g. tool rounds + 503 retry) -> 10 - 6 = 4 remaining (< 6), so Row 2 must NOT start
    fake_stream = {
        "final_answer": "ok",
        "citations": [],
        "retrieved_context": [],
        "tool_calls": [],
        "tool_durations": [],
        "time_to_first_tool_s": 0.1,
        "llm_calls": 6,
        "total_latency_s": 1.0,
        "ttft_s": 0.5,
        "input_tokens": 100,
        "output_tokens": 20,
        "error": False,
        "timeout": False,
        "error_message": None,
    }
    with patch("evals.scripts.run_application_generate.QuotaLedger", lambda: QuotaLedger(path=ledger_path, daily_limit=400, buffer=30)), \
         patch("evals.scripts.run_application_generate.httpx.Client", return_value=mock_client), \
         patch("evals.scripts.run_application_generate._fetch_github_head_sha", return_value="abc"), \
         patch("evals.scripts.run_application_generate._create_session", return_value="s1"), \
         patch("evals.scripts.run_application_generate._stream_question", return_value=fake_stream), \
         patch("evals.scripts.run_application_generate.append_quota_ledger"):
        run_generation(dataset_path=str(ds_path), output_path=str(out_path), rpm=0, run_id="r_test")

    written = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["question_id"] for r in written] == ["rp-001"]
    assert QuotaLedger(path=ledger_path, daily_limit=400, buffer=30).remaining_budget() == 4
    with pytest.raises(QuotaExceededError):
        QuotaLedger(path=ledger_path, daily_limit=400, buffer=30).check_budget(96)


def test_eval_daily_limit_override_requires_allow_higher_cap(tmp_path, monkeypatch, capsys):
    from evals.regression.quota import QuotaLedger

    ledger_path = str(tmp_path / "quota_ledger.json")
    monkeypatch.setenv("EVAL_DAILY_LIMIT", "500")
    with pytest.raises(ValueError, match="--allow-higher-cap"):
        QuotaLedger(path=ledger_path)

    ledger = QuotaLedger(path=ledger_path, allow_higher_cap=True)
    assert ledger.daily_limit == 500
    assert "WARNING: Daily Gemini limit overridden to 500" in capsys.readouterr().err






