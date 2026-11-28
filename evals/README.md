# RepoPilot Evaluation Suite (`evals/`)

This directory houses all components, datasets, runners, tests, and experiment logs for evaluating RepoPilot's multi-stage retrieval architecture and AI agent workflows.

## Directory Structure

```
evals/
├── README.md                     # Evaluation guide & overview
├── RESULTS.md                    # Benchmark scorecards, calibrations & progression reports
├── data/
│   ├── golden_v1.jsonl           # Immutable 22-query baseline dataset
│   ├── golden_v2.jsonl           # 32-query dual-target dataset (26 answerable, 6 unanswerable)
│   └── symbol_ranges.json        # Precomputed AST line ranges for 41 symbol targets
├── scripts/
│   ├── bootstrap_ci.py           # 95% Bootstrap confidence intervals calculator (B=2000)
│   ├── eval_agent.py             # LangSmith & local agent comprehension/tool evaluation suite
│   ├── eval_chunking.py          # AST vs token chunking structural evaluator
│   ├── eval_llm_judge.py         # LLM-as-a-judge evaluation (DeepEval methodology)
│   ├── eval_reranker.py          # Cross-encoder reranker ceiling, lift & latency evaluator
│   ├── index_local_snapshot.py   # Dual-corpus snapshot freeze & PostgreSQL indexer
│   ├── log_langsmith.py          # LangSmith experiment logging & tracking
│   ├── metrics.py                # Deterministic IR metrics (Hit@k, Recall@k, Precision@k, MRR, nDCG@k)
│   ├── precompute_symbols.py     # AST symbol line range precomputer
│   └── run_eval.py               # Main retrieval benchmark runner (dual-corpus, multi-stage)
├── tests/
│   ├── test_agent_evaluation.py  # Unit tests for LangSmith evaluators and offline runner
│   ├── test_dual_corpus.py       # Corpus isolation & database partition tests
│   └── test_eval_metrics.py      # Unit tests for deterministic IR metrics & nDCG deduplication
└── runs/                         # Official baselines, benchmark runs, and diagnostic reports
```

## Running Evaluations

### 1. Snapshot Ingestion (Dual-Corpus)
```bash
# Index Full-Index corpus (includes documentation)
python evals/scripts/index_local_snapshot.py --corpus full

# Index Code-Only corpus (pure source code, excludes docs/)
python evals/scripts/index_local_snapshot.py --corpus code
```

### 2. Multi-Stage Retrieval Benchmarks
```bash
# Code-Only File-level evaluation (k_pool=50)
python evals/scripts/run_eval.py --corpus code --level file --k-pool 50

# Code-Only Symbol-level evaluation (k_pool=50)
python evals/scripts/run_eval.py --corpus code --level symbol --k-pool 50

# Full-Index File-level evaluation (k_pool=50)
python evals/scripts/run_eval.py --corpus full --level file --k-pool 50

# Full-Index Symbol-level evaluation (k_pool=50)
python evals/scripts/run_eval.py --corpus full --level symbol --k-pool 50
```

### 3. Statistical Confidence Intervals
```bash
python evals/scripts/bootstrap_ci.py evals/runs/run_code_file_<timestamp>.json
```

### 4. Running Evaluation Tests
```bash
# Run all evaluation-specific tests
pytest evals/tests

# Run entire repository test suite (backend + evals)
pytest backend evals/tests
```

### 5. Application-Level Evaluation (Level 3)

On Windows, the FastAPI backend uses `psycopg` async connections for LangGraph checkpointing, which requires `SelectorEventLoop` instead of the default `ProactorEventLoop`. Start the backend with:

```powershell
cd backend
.\.venv\Scripts\python.exe -c "import asyncio, uvicorn; asyncio.run(uvicorn.Server(uvicorn.Config('app.main:app', host='127.0.0.1', port=8000)).serve(), loop_factory=asyncio.SelectorEventLoop)"
```

Then run generation (decoupled from judging):

```powershell
backend\.venv\Scripts\python.exe evals/scripts/run_application_generate.py --dry-run
backend\.venv\Scripts\python.exe evals/scripts/run_application_generate.py --limit 3
backend\.venv\Scripts\python.exe evals/scripts/run_application_generate.py
```

---

## Regression Evals (`evals/regression/`)

The regression suite compares a candidate run against a frozen baseline on `evals/data/golden_v2.jsonl` (LF-normalized SHA-256 `d9c88142...`), checks per-question flips and noise thresholds, and returns `PASS`, `FAIL`, or `NEEDS REVIEW`.

### 1. How to Run
- **Local FAST tier (0 LLM quota, requires local PostgreSQL):**
  ```bash
  make regress
  # or directly:
  backend/.venv/Scripts/python.exe evals/regression/run_suite.py --tier fast --compare evals/regression/baselines/fast.json
  ```
- **Local FAST-LOCAL tier (Ollama temp 0 / seed 42, no judge):**
  ```bash
  make regress-local
  ```
  > **Note:** `FAST-LOCAL` is sensitive to context formatting (path/line headers) but insensitive to citation-instruction wording on `qwen2.5-coder:1.5b`, so it does not guard prompt wording. Because `qwen2.5-coder:1.5b` has ~2–3 natural flips per run, `FAST-LOCAL` detects only large generation regressions (roughly `>= 5` questions); finer detection comes from the judged tiers.
- **FULL tier (judge-based; guarded by `evals/regression/quota_ledger.json` against 500 req/day - 30 buffer = 470 safe cap):**
  - `generator`: **~218** uncached Gemini requests (`~8.4`/row)
  - `triad`: **~355** uncached Gemini requests (`~13.6`/row; remaining 15 rows from `triad_full_v2_20261128` ≈ **~205** requests)
  - `application` (Level 3): **~204** requests (`92` gen + `66` judge Pass A + `46` safety), or **~229** with Pass B correctness (`+25` requests), plus `~25–30` for 5-question noise calibration
  ```bash
  backend/.venv/Scripts/python.exe evals/regression/run_suite.py --tier full --suite generator
  backend/.venv/Scripts/python.exe evals/regression/run_suite.py --tier full --suite triad
  backend/.venv/Scripts/python.exe evals/regression/run_suite.py --tier full --suite application
  ```
- **DB-free CI checks (runs automatically on every PR):**
  ```bash
  make regress-test
  ```

### 2. How to Read the Report
`compare.py` prints a metric delta table, per-question `PASS -> FAIL` / `FAIL -> PASS` flips, and a final verdict:
- **`PASS`** (exit `0`): All deterministic metrics are unchanged or improved, and all noisy metrics are within `max(2*std, 1/n, 0.02)`.
- **`NEEDS REVIEW`** (exit `2`): Mixed improvements and regressions, a single pass-rate question flip (`1` flip), advisory latency regression (`p50`/`p95`), or Level 3 quality regression while generation noise is unmeasured.
- **`FAIL`** (exit `1`): Deterministic regression (`delta != 0`), judge regression beyond noise, `>=2` pass-rate flips, hard-floor breach, a **new** safety failing case ID (outside `safety_known_issues`), or incompatible metadata (`golden_sha256_lf`, `judge_model`, `generator_model`, `-latest` alias, or model-fallback contamination).

### 4. Noise Calibration & Provisional Thresholds
- Noise artifacts live under `evals/regression/noise/` (e.g., `generator_noise_20261128.json` and `noise_samples.jsonl`).
- **Ceiling-subset caveat:** On the 5-question noise calibration (`rp-002`, `rp-012`, `rp-016`, `rp-018`, `rp-025`), `faithfulness` hit `[1.0, 1.0, 1.0]` (`std = 0`) while full 26-question runs ranged `0.894 / 0.952 / 0.932`, and `correctness` projected `0.0072` vs observed `~0.04` spread (`0.535 / 0.569 / 0.573`). Because $\sigma/\sqrt{26}$ underestimates real run-to-run variance, judged generator metrics use **provisional two-band thresholds** (`|delta| > 0.0385` → `NEEDS REVIEW`; `|delta| > 0.08` → `FAIL`) until tightened from observed no-code-change full runs in `noise_samples.jsonl`.
- `generator.unanswerable_pass_rate` and `generator.out_of_scope_pass_rate` (`0/3` at baseline) are **tracked, not gated**.

### 5. When to Promote a Baseline
Promotion is **never automatic**. Promote a new baseline only after an intentional improvement or deliberate dataset migration (`golden_v3`):
```bash
backend/.venv/Scripts/python.exe evals/regression/promote.py \
  --candidate evals/regression/runs/<run>.json \
  --baseline evals/regression/baselines/<tier>.json \
  --reason "Describe what changed and why this is the new baseline" \
  --confirm
```
