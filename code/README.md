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
- Per-model call counts, input/output tokens, and estimated USD costs from the final run are recorded in `evaluation/usage_report.md`.
