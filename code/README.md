# Campaign Budget Allocation Agent & Two-Tier Evaluator

## Setup

Using `uv` (or standard `pip`) with Python 3.12+ from the repository root (containing `dataset/`):

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r pyproject.toml
cp .env.example .env
# Populate GEMINI_API_KEY (and optional GROQ_API_KEY / OPENAI_API_KEY) in .env
```

## Reproduce `output.csv` and Evaluation Reports

1. (Optional) Verify active Gemini model slugs and populate the creative index cache (`creative_index.json`):
   ```bash
   python3 media/check_models.py
   python3 media/indexer.py
   ```
2. Generate `output.csv` at the repository root across all 500 scored requests:
   ```bash
   python3 main.py --dataset scored --run-name scored --sync-code-eval
   ```
   *(When running from the parent repository root containing `code/` and `dataset/`, run `python3 code/main.py --dataset scored --run-name scored --sync-code-eval`.)*
3. Run the two-tier evaluator across the scored run to produce `evaluation/evaluation.md`:
   ```bash
   python3 evaluation/main.py --dataset scored --run-name scored --tier1-and-tier2 --sync-code-eval
   ```

## Architecture

- **Deterministic Data & Math (`data/`, `math_engine/`, `schemas/`):** Enforces strict `reported_on <= as_of` and `effective_on <= as_of` cutoffs, numeric-suffix snapshot deduplication for `outcome_reports` and `secondary_reports`, separation of active vs. future-scheduled `ad_limits`, peer scope exclusion (`ad_source = 'peer'`), carousel `media_path` splitting, cohort stress-testing/pooling, day-zero test feasibility, and greedy/`scipy.optimize.milp` constrained allocation.
- **Multimodal Creative Index (`media/`):** Caches structured copy, carousel slide, and timestamped video segment inspections (`creative_index.json`) deduplicated across shared media files, with live `inspect_media_detail` fallback.
- **Agent Loop (`agent/`):** PydanticAI `Agent` pre-bundling `build_case_bundle` + cached creatives into Turn 1, invoking deterministic math/allocator/media tools, and running `simulate_allocation_and_test` + `@output_validator` repair retries before writing per-case checkpoints and `output.csv`.

## How Comparisons Are Used

- **Completed A/B Tests (`status: "analyzed"`):** `build_case_bundle` retrieves `ab_tests` with `reported_on <= as_of`, links deliveries per arm, pools multi-delivery arms via `pool_deliveries`, checks whether only one creative/placement element varied vs. confounded multi-variable changes, and judges outcomes and secondary limits strictly at `as_of`.
- **Proposed Tests (`status: "proposed"`):** Specifies `arms`, `varied`, `held_fixed`, `decision_rule`, and uses `compute_test_feasibility` for media + setup cost, remaining budget availability (`fits_budget`), and day-zero delivery + review settlement dates (`fits_deadline`).

## How the Evaluator Reviews Decisions

- **Tier 1 (Deterministic):** Independently verifies `output.csv` schema, `as_of` cutoff on all cited SQLite records, `eligible == 1`, peer exclusion, active scope/ad caps, budget reconciliation, metric arithmetic against deduped SQLite snapshots, and tool trajectory coverage in `traces/`.
- **Tier 2 (LLM-as-a-Judge):** Uses `JUDGE_MODEL` with a typed Pydantic rubric (`JudgeRubricVerdict`) grading `evidence_grounding`, `ab_and_peer_reasoning`, `decision_and_abstention_quality`, and `creative_actionability`.

## Nondeterminism & Cost Notes

- Although `temperature=0.0` is used for structured extraction and deterministic tools handle all numeric allocations/math, LLM responses across runs and `FallbackModel` failovers introduce minor wording/citation-order nondeterminism.
- Per-phase model call counts, input/output tokens, and equivalent USD costs from the final run are recorded in `evaluation/usage_report.md` (`2,332` persisted Phase 3+4 calls, `21,599,651` tokens, `$1.918984` eq. cost; plus `221/221` Phase 2 creative entries across `114` deduplicated VLM signatures).

## Verified Results & Calibration Highlights

- **Offline Test Suite (`pytest -v -m "not live_api"`):** `41 passed, 1 deselected` covering deterministic cutoff/snapshot dedup, constrained greedy/`milp` optimization, creative cache schemas, agent tool invariants, chaos fault injection, and strict ZIP/CSV packaging.
- **37-Sample Calibration (`sample_cal_v2` vs. `sample_cal` baseline, `evaluation/model_comparison.md`):**
  - **Tier 1 Pass:** **37 / 37 (100.0%)** (up from 35/37)
  - **Exact Allocation Match & Unallocated Match vs. GT:** **37 / 37 (100.0%, `$0.00` Mean L1 Delta)**
  - **Tier 2 Judge Pass:** **35 / 37 (94.6%)** (up `+43.2 pp` from `19 / 37` = `51.4%`, eliminating all `creative_ungrounded`, `ab_confounding_miss`, `abstention_or_test_error`, `fabricated_citation`, `eligibility_violation`, and `math_drift` failures)
  - **Cost Efficiency:** `google:gemini-3.1-flash-lite` cut equivalent agent token cost by **-63.6%** (`$0.227572` vs. `$0.625267` on `gemini-3.5-flash-lite`) while reducing output tokens by `-75.4%`.
- **500-Case Pre-Flight Shift Audit (`evaluation/shift_audit_500.md`):**
  - 0 `build_case_bundle` / `build_case_prompt` exceptions across all 500 cases (max prompt length `20,999` chars).
  - Identified and handled unseen shifts vs. sample: `16` `net_value` cases missing CSV `outcome_value_usd` (prose per-ad contributions), `64` `min_confirmed_outcomes` cases, `23` unseen secondary metrics, `3` unseen platforms (`Google Ads`, `LinkedIn`, `YouTube`), and `139` unseen `ad_limits.reason` strings.
- **500-Case Scored Run (`evaluation/evaluation.md`):**
  - **Tier 1 Deterministic Pass:** **500 / 500 (100.0%)** (`math_drift=0`, `budget_mismatch=0`, `ab_confounding_miss=0`, `fabricated_citation=0`, `future_limit_used=0`, `peer_allocated=0`)
  - **Tier 2 Judge Pass:** **490 / 500 (98.0%)** — improved from `471 / 500 (94.2%)` via blocking Opt-Verifier checks, required cohort/test math, and strict `PrimaryMetric` null invariants in a surgical 29-case re-run.
