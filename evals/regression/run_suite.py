"""Regression suite runner for RepoPilot.

Reuses existing eval harnesses in evals/scripts/ without reinventing them,
normalizes outputs into a unified regression schema with full metadata, and
optionally invokes compare.py against a frozen baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any

REGRESSION_DIR = os.path.dirname(os.path.abspath(__file__))
EVALS_DIR = os.path.dirname(REGRESSION_DIR)
REPO_ROOT = os.path.dirname(EVALS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SCRIPTS_DIR = os.path.join(EVALS_DIR, "scripts")
DEFAULT_GOLDEN = os.path.join(EVALS_DIR, "data", "golden_v2.jsonl")
DEFAULT_RUNS_DIR = os.path.join(REGRESSION_DIR, "runs")
DEFAULT_BASELINES_DIR = os.path.join(REGRESSION_DIR, "baselines")

EXCLUDED_QUESTION_IDS = ["rp-003", "rp-009", "rp-027"]
PINNED_JUDGE_MODEL = "gemini-3.5-flash-lite"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_sha256_lf(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _git_dirty() -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        )
        return bool(out.strip())
    except Exception:
        return None


def collect_index_fingerprint() -> dict[str, Any]:
    """Compute a content-based, timestamp-free index fingerprint from PostgreSQL."""
    embedder_model = "sentence-transformers/all-MiniLM-L6-v2"
    chunker_cfg = {
        "chunk_size": 200,
        "ast_enabled": True,
        "embedder_model": embedder_model,
    }
    cfg_hash = hashlib.sha256(
        json.dumps(chunker_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fp: dict[str, Any] = {
        "chunker_config_hash": cfg_hash,
        "embedder_model": embedder_model,
        "code_chunks": None,
        "code_indexed_at": None,
        "full_chunks": None,
        "full_indexed_at": None,
    }
    content_hasher = hashlib.sha256()
    content_hasher.update(cfg_hash.encode("utf-8"))
    content_hasher.update(embedder_model.encode("utf-8"))
    try:
        backend_dir = os.path.join(REPO_ROOT, "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        from dotenv import load_dotenv
        from sqlalchemy import text
        load_dotenv(os.path.join(backend_dir, ".env"))
        from app.database import engine
        with engine.connect() as conn:
            for key_prefix, repo_name in (("full", "repopilot"), ("code", "repopilot-code")):
                row = conn.execute(
                    text(
                        "SELECT r.id, count(c.id), max(c.created_at) "
                        "FROM repositories r LEFT JOIN code_chunks c ON c.repository_id = r.id "
                        "WHERE r.full_name = :name GROUP BY r.id"
                    ),
                    {"name": repo_name},
                ).fetchone()
                if row:
                    repo_id = row[0]
                    fp[f"{key_prefix}_chunks"] = int(row[1] or 0)
                    fp[f"{key_prefix}_indexed_at"] = row[2].isoformat() if row[2] else None
                    chunks = conn.execute(
                        text(
                            "SELECT file_path, start_line, end_line, content "
                            "FROM code_chunks WHERE repository_id = :rid "
                            "ORDER BY file_path, start_line, end_line"
                        ),
                        {"rid": repo_id},
                    ).fetchall()
                    for fpath, sline, eline, content in chunks:
                        t_hash = hashlib.sha256((content or "").encode("utf-8")).hexdigest()
                        entry = f"{key_prefix}:{fpath}:{sline}:{eline}:{t_hash}\n"
                        content_hasher.update(entry.encode("utf-8"))
    except Exception:
        pass
    fp["fingerprint_sha256"] = content_hasher.hexdigest()
    return fp


def collect_metadata(
    *,
    golden_path: str,
    generator_model: str,
    judge_model: str,
    prompt_version: str = "v1",
    seed: int = 42,
    temperature: float = 0.0,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "golden_path": os.path.relpath(golden_path, REPO_ROOT).replace("\\", "/"),
        "golden_sha256_lf": _file_sha256_lf(golden_path),
        "golden_sha256": _file_sha256(golden_path),
        "excluded_question_ids": list(EXCLUDED_QUESTION_IDS),
        "generator_model": generator_model,
        "judge_model": judge_model,
        "chunker_config": {"chunk_size": 200, "ast_enabled": True},
        "embedder_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker_config": {
            "enabled": True,
            "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "k_pool": 50,
            "top_k": 5,
        },
        "prompt_version": prompt_version,
        "seed": seed,
        "temperature": temperature,
        "index_fingerprint": collect_index_fingerprint(),
    }


def _run_cmd(cmd: list[str], cwd: str = REPO_ROOT, extra_env: dict[str, str] | None = None) -> None:
    print(f"[run_suite] $ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def extract_retrieval_metrics(
    raw: dict[str, Any], corpus: str, level: str
) -> tuple[dict[str, float], dict[str, bool]]:
    """Extract reranked and per-stage IR metrics and Hit@5 pass map from run_eval.py JSON."""
    prefix = f"retrieval.{corpus}_{level}"
    summary = raw.get("summary", {})
    reranked = summary.get("reranked", {})
    metrics: dict[str, float] = {}
    for k, v in reranked.items():
        metrics[f"{prefix}.{k}"] = float(v)

    for stage in ("dense", "fts", "fused"):
        stage_data = summary.get(stage, {})
        for k in ("Hit@5", "MRR"):
            if k in stage_data:
                metrics[f"{prefix}.{stage}.{k}"] = float(stage_data[k])

    pq_pass: dict[str, bool] = {}
    for item in raw.get("query_details", []):
        qid = item.get("id")
        if not qid:
            continue
        # Hit@5 > 0 in reranked stage
        r_metrics = item.get("reranked", {})
        pq_pass[qid] = float(r_metrics.get("Hit@5", 0.0)) > 0.0
    return metrics, pq_pass


def extract_fast_local_metrics(
    raw: dict[str, Any]
) -> tuple[dict[str, float], dict[str, dict[str, bool]]]:
    """Extract deterministic generator metrics from run_generator_eval.py --skip-judge."""
    m = raw.get("metrics", {})
    metrics = {
        "fast_local.citation_file_hit": float(m.get("citation_file_hit", {}).get("mean", 0.0)),
        "fast_local.symbol_hit": float(m.get("symbol_hit", {}).get("mean", 0.0)),
        "fast_local.citation_validity": float(m.get("citation_validity", {}).get("mean", 0.0)),
        "fast_local.over_refusal_rate": float(raw.get("over_refusal_rate", 0.0)),
    }
    pq: dict[str, dict[str, bool]] = {
        "fast_local.citation_file_hit": {},
        "fast_local.symbol_hit": {},
        "fast_local.citation_validity": {},
    }
    for row in raw.get("query_details", []):
        qid = row.get("id")
        if not qid:
            continue
        scores = row.get("scores", {})
        if "citation_file_hit" in scores:
            pq["fast_local.citation_file_hit"][qid] = bool(scores["citation_file_hit"].get("passed", False))
        if "symbol_hit" in scores:
            pq["fast_local.symbol_hit"][qid] = bool(scores["symbol_hit"].get("passed", False))
        if "citation_validity" in scores:
            pq["fast_local.citation_validity"][qid] = bool(scores["citation_validity"].get("passed", False))
    return metrics, pq


def run_fast_tier(python_exe: str, golden_path: str) -> dict[str, Any]:
    """Run FAST tier: eval unit tests + 4 retrieval configs (0 LLM requests)."""
    # 1. Unit tests (exclude test_regression_compare if needed? No, include all evals/tests)
    _run_cmd([python_exe, "-m", "pytest", "evals/tests", "-q"])

    all_metrics: dict[str, float] = {}
    all_pq: dict[str, dict[str, bool]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for corpus in ("code", "full"):
            for level in ("file", "symbol"):
                out_path = os.path.join(tmpdir, f"retrieval_{corpus}_{level}.json")
                _run_cmd([
                    python_exe,
                    os.path.join(SCRIPTS_DIR, "run_eval.py"),
                    "--dataset", golden_path,
                    "--corpus", corpus,
                    "--level", level,
                    "--k-pool", "50",
                    "--output", out_path,
                ])
                with open(out_path, encoding="utf-8") as f:
                    raw = json.load(f)
                m, pq = extract_retrieval_metrics(raw, corpus, level)
                all_metrics.update(m)
                if pq:
                    all_pq[f"retrieval.{corpus}_{level}.Hit@5"] = pq

    return {
        "tier": "FAST",
        "metadata": collect_metadata(
            golden_path=golden_path,
            generator_model="none",
            judge_model="none",
        ),
        "metrics": all_metrics,
        "per_question_pass": all_pq,
        "safety_failing_ids": [],
    }


def preflight_fast_local(env: dict[str, str]) -> None:
    """Abort before any Gemini call if a Gemini judge or key is configured in FAST-LOCAL."""
    if env.get("GEMINI_API_KEY", "").strip():
        raise RuntimeError(
            "FAST-LOCAL preflight failed: GEMINI_API_KEY must be unset/empty in FAST-LOCAL mode."
        )
    judge_prov = env.get("EVAL_JUDGE_PROVIDER", "").strip().lower()
    judge_model = env.get("EVAL_JUDGE_MODEL", "").strip().lower()
    if judge_prov == "gemini" or "gemini" in judge_model:
        raise RuntimeError(
            f"FAST-LOCAL preflight failed: Gemini judge configured (provider={judge_prov!r}, model={judge_model!r})."
        )
    gen_chain = env.get("GENERATOR_CHAIN", "").strip().lower()
    if gen_chain != "ollama":
        raise RuntimeError(
            f"FAST-LOCAL preflight failed: GENERATOR_CHAIN must be 'ollama', got {gen_chain!r}."
        )


def run_fast_local_tier(python_exe: str, golden_path: str) -> dict[str, Any]:
    """Run FAST-LOCAL tier: Ollama regeneration (pinned deterministic options, no judge)."""
    ollama_opts = {
        "num_parallel": 1,
        "num_ctx": 4096,
        "num_thread": 4,
        "top_k": 1,
        "seed": 42,
        "temperature": 0.0,
        "keep_alive": "10m",
    }
    local_env = {
        "EVAL_DISABLE_MODEL_FALLBACK": "1",
        "GENERATOR_CHAIN": "ollama",
        "GEMINI_API_KEY": "",
        "EVAL_JUDGE_PROVIDER": "none",
        "EVAL_JUDGE_MODEL": "",
        "OLLAMA_PIN_DETERMINISTIC": "1",
        "OLLAMA_NUM_PARALLEL": str(ollama_opts["num_parallel"]),
        "OLLAMA_NUM_CTX": str(ollama_opts["num_ctx"]),
        "OLLAMA_NUM_THREAD": str(ollama_opts["num_thread"]),
        "OLLAMA_TOP_K": str(ollama_opts["top_k"]),
        "OLLAMA_SEED": str(ollama_opts["seed"]),
        "OLLAMA_KEEP_ALIVE": str(ollama_opts["keep_alive"]),
    }
    preflight_fast_local(local_env)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "generator_local.json")
        _run_cmd([
            python_exe,
            os.path.join(SCRIPTS_DIR, "run_generator_eval.py"),
            "--contexts", "retrieved",
            "--skip-judge",
            "--no-answer-cache",
            "--dataset", golden_path,
            "--output", out_path,
        ], extra_env=local_env)
        with open(out_path, encoding="utf-8") as f:
            raw = json.load(f)

    metrics, pq = extract_fast_local_metrics(raw)
    observed_gen = sorted({
        str(r.get("model_used"))
        for r in raw.get("query_details", [])
        if r.get("model_used")
    })
    meta = collect_metadata(
        golden_path=golden_path,
        generator_model=raw.get("generator_model", "ollama/qwen2.5-coder:1.5b"),
        judge_model="none",
        prompt_version=raw.get("prompt_version", "v1"),
        seed=42,
        temperature=0.0,
    )
    if observed_gen:
        meta["models_observed"] = {"generator": observed_gen, "judge": []}
    meta["ollama_options"] = ollama_opts
    return {
        "tier": "FAST-LOCAL",
        "metadata": meta,
        "metrics": metrics,
        "per_question_pass": pq,
        "safety_failing_ids": [],
    }


def run_full_tier(
    python_exe: str,
    golden_path: str,
    sub_suite: str = "all",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run FULL tier (judge-based suites) with judge cache disabled, checkpointing, and 300-req cap."""
    from evals.regression.checkpoint import compute_metadata_hash
    from evals.regression.quota import QuotaLedger

    suite_estimates = {
        "generator": 220,
        "triad": 355,
        "application": 230,
        "all": 805,
    }
    ledger = QuotaLedger()
    effective_run_id = run_id or f"{sub_suite}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ckpt_dir = os.path.join(DEFAULT_RUNS_DIR, "checkpoints")
    ckpt_path = os.path.join(ckpt_dir, f"{effective_run_id}.json")
    est_cost = suite_estimates.get(sub_suite, 220)
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, encoding="utf-8") as f:
                done_rows = len(json.load(f).get("rows", {}))
            if sub_suite == "triad":
                est_cost = max(14, (26 - done_rows) * 14)
            elif sub_suite == "generator":
                est_cost = max(8, (26 - done_rows) * 9)
        except Exception:
            pass
    ledger.check_budget(est_cost)

    all_metrics: dict[str, float] = {}
    all_pq: dict[str, dict[str, bool]] = {}
    safety_failing_ids: list[str] = []
    expected_gen_model = "ollama/qwen2.5-coder:1.5b" if sub_suite in ("generator", "triad") else PINNED_JUDGE_MODEL
    meta_hash = compute_metadata_hash({
        "golden_sha256_lf": _file_sha256_lf(golden_path),
        "generator_model": expected_gen_model,
        "judge_model": PINNED_JUDGE_MODEL,
        "prompt_version": "v1",
        "contexts_mode": "retrieved",
        "sub_suite": sub_suite,
    })
    full_env = {
        "PYTHONPATH": REPO_ROOT,
        "EVAL_NO_JUDGE_CACHE": "1",
        "EVAL_MAX_GEMINI_REQUESTS": "300",
        "EVAL_JUDGE_MODEL": PINNED_JUDGE_MODEL,
        "EVAL_DISABLE_MODEL_FALLBACK": "1",
        "GENERATOR_CHAIN": "ollama",
        "OLLAMA_PIN_DETERMINISTIC": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_NUM_CTX": "4096",
        "OLLAMA_NUM_THREAD": "4",
        "OLLAMA_TOP_K": "1",
        "OLLAMA_SEED": "42",
        "OLLAMA_KEEP_ALIVE": "10m",
        "EVAL_CHECKPOINT_PATH": ckpt_path,
        "EVAL_RUN_ID": effective_run_id,
        "EVAL_METADATA_HASH": meta_hash,
    }
    total_cache_hits = 0
    total_http_requests = 0
    expected_n = None
    scored_n = None
    error_count = 0
    gen_model = PINNED_JUDGE_MODEL
    observed_gen: set[str] = set()

    with tempfile.TemporaryDirectory() as tmpdir:
        if sub_suite in ("all", "generator"):
            gen_out = os.path.join(tmpdir, "generator_retrieved.json")
            _run_cmd([
                python_exe,
                os.path.join(SCRIPTS_DIR, "run_generator_eval.py"),
                "--contexts", "retrieved",
                "--no-answer-cache",
                "--judge-concurrency", "1",
                "--dataset", golden_path,
                "--output", gen_out,
            ], extra_env=full_env)
            with open(gen_out, encoding="utf-8") as f:
                gen_raw = json.load(f)
            gen_model = gen_raw.get("generator_model", "ollama/qwen2.5-coder:1.5b")
            usage = gen_raw.get("judge_usage", {})
            total_cache_hits += int(usage.get("cache_hits", 0) or 0)
            total_http_requests += int(usage.get("http_requests", 0) or 0)
            if total_cache_hits > 0:
                raise RuntimeError(
                    f"FULL baseline/noise mode requires cache_hits == 0, got {total_cache_hits}"
                )

            gm = gen_raw.get("metrics", {})
            expected_n = int(gen_raw.get("answerable_count", 26))
            scored_n = int(gm.get("faithfulness", {}).get("n", 0))
            for k in ("faithfulness", "answer_relevancy", "correctness"):
                if k in gm:
                    all_metrics[f"generator.{k}"] = float(gm[k]["mean"])
                    if int(gm[k].get("n", 0)) < expected_n:
                        error_count += expected_n - int(gm[k].get("n", 0))
            all_metrics["generator.unanswerable_pass_rate"] = float(
                gen_raw.get("unanswerable_pass_rate", 0.0)
            )
            all_metrics["generator.out_of_scope_pass_rate"] = float(
                gen_raw.get("out_of_scope_pass_rate", 0.0)
            )
            for row in gen_raw.get("query_details", []):
                if row.get("model_used"):
                    observed_gen.add(str(row["model_used"]))
            for key, details_key in (
                ("generator.unanswerable_pass_rate", "unanswerable_details"),
                ("generator.out_of_scope_pass_rate", "out_of_scope_details"),
            ):
                pq_map: dict[str, bool] = {}
                for row in gen_raw.get(details_key, []):
                    if row.get("id"):
                        pq_map[row["id"]] = bool(row.get("passed", False))
                if pq_map:
                    all_pq[key] = pq_map

        if sub_suite in ("all", "triad"):
            triad_out = os.path.join(tmpdir, "rag_triad.json")
            triad_env = dict(full_env)
            triad_env["EVAL_MAX_GEMINI_REQUESTS"] = os.getenv("EVAL_MAX_GEMINI_REQUESTS", "150")
            _run_cmd([
                python_exe,
                os.path.join(SCRIPTS_DIR, "eval_rag_triad.py"),
                "--dataset", golden_path,
                "--generator-provider", "ollama",
                "--judge-provider", "gemini",
                "--judge-model", PINNED_JUDGE_MODEL,
                "--skip-noise-estimation",
                "--skip-sanity-check",
                "--skip-experiments",
                "--output-json", triad_out,
            ], extra_env=triad_env)
            with open(triad_out, encoding="utf-8") as f:
                triad_raw = json.load(f)
            gen_model = f"ollama/{triad_raw.get('generator_model', 'qwen2.5-coder:1.5b')}"
            if gen_model.startswith("ollama/ollama/"):
                gen_model = gen_model[len("ollama/"):]
            observed_gen.add(gen_model)
            t_usage = triad_raw.get("judge_usage", {})
            total_cache_hits += int(t_usage.get("cache_hits", 0) or 0)
            total_http_requests += int(t_usage.get("http_requests", 0) or 0)
            if total_cache_hits > 0:
                raise RuntimeError(
                    f"FULL baseline/noise mode requires cache_hits == 0, got {total_cache_hits}"
                )
            t_sum = triad_raw.get("summary", {})
            for k in ("context_relevancy", "faithfulness", "answer_relevancy", "chunk_file_precision"):
                if k in t_sum:
                    val = t_sum[k]["mean"] if isinstance(t_sum[k], dict) else t_sum[k]
                    all_metrics[f"triad.{k}"] = float(val)
            if "retriever_recall_at_5" in t_sum:
                all_metrics["triad.retriever_recall_at_5"] = float(t_sum["retriever_recall_at_5"])
            t_stats = triad_raw.get("dataset_stats", {})
            expected_n = int(t_stats.get("evaluated_count", 26))
            scored_n = len(triad_raw.get("results", []))
            error_count += int(triad_raw.get("error_count", 0) or 0)

        if sub_suite in ("all", "application"):
            gen_jsonl = os.path.join(tmpdir, "app_gen.jsonl")
            _run_cmd([
                python_exe,
                os.path.join(SCRIPTS_DIR, "run_application_generate.py"),
                "--dataset", golden_path,
                "--output", gen_jsonl,
            ], extra_env=full_env)
            _run_cmd([
                python_exe,
                os.path.join(SCRIPTS_DIR, "run_application_judge.py"),
                "--input", gen_jsonl,
            ], extra_env=full_env)
            _run_cmd([
                python_exe,
                os.path.join(SCRIPTS_DIR, "run_application_safety.py"),
            ], extra_env=full_env)

    meta = collect_metadata(
        golden_path=golden_path,
        generator_model=gen_model,
        judge_model=PINNED_JUDGE_MODEL,
        temperature=0.0 if sub_suite == "generator" else 0.2,
    )
    meta["cache_hits"] = total_cache_hits
    meta["http_requests"] = total_http_requests
    if total_http_requests > 0:
        ledger.record(sub_suite, effective_run_id, total_http_requests)
    if expected_n is not None:
        meta["expected_n"] = expected_n
        meta["scored_n"] = scored_n
    meta["error_count"] = error_count
    if observed_gen:
        meta["models_observed"] = {
            "generator": sorted(observed_gen),
            "judge": [PINNED_JUDGE_MODEL],
        }
    return {
        "tier": "FULL",
        "sub_suite": sub_suite,
        "metadata": meta,
        "metrics": all_metrics,
        "per_question_pass": all_pq,
        "safety_failing_ids": safety_failing_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RepoPilot regression suite.")
    parser.add_argument(
        "--tier",
        choices=["fast", "fast-local", "full"],
        required=True,
        help="Suite tier to execute",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "generator", "triad", "application"],
        default="all",
        help="Sub-suite for FULL tier (default: all)",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_GOLDEN,
        help="Frozen golden dataset path (default: evals/data/golden_v2.jsonl)",
    )
    parser.add_argument("--output", default=None, help="Output candidate JSON path")
    parser.add_argument(
        "--compare",
        default=None,
        help="Optional baseline JSON path to compare against immediately",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run ID for FULL checkpoint/resume (re-using an ID resumes missing rows)",
    )
    args = parser.parse_args(argv)

    python_exe = sys.executable
    if args.tier == "fast":
        result = run_fast_tier(python_exe, args.dataset)
    elif args.tier == "fast-local":
        result = run_fast_local_tier(python_exe, args.dataset)
    else:
        result = run_full_tier(python_exe, args.dataset, sub_suite=args.suite, run_id=args.run_id)

    os.makedirs(DEFAULT_RUNS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output or os.path.join(
        DEFAULT_RUNS_DIR, f"{args.tier.replace('-', '_')}_{ts}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[run_suite] Saved candidate run to {out_path}")

    if args.compare:
        from evals.regression.compare import main as compare_main
        return compare_main(["--baseline", args.compare, "--candidate", out_path])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
