# Calibration Model Comparison: `sample_cal` vs. `sample_cal_v2`

Side-by-side comparison across the 37-case sample calibration dataset (`dataset/sample_output.csv`) measured directly from `checkpoints/` and `traces/` under the current deterministic Tier 1 verifier and Tier 2 judge outputs.

## Aggregate Metrics

| Metric | `sample_cal` (Pre-Fix Baseline) | `sample_cal_v2` (Post-Fix + Bridges 2 & 4) | Delta |
| :--- | :---: | :---: | :---: |
| **Active Responding Agent Model** | `google:gemini-3.5-flash-lite` (37/37) | `google:gemini-3.1-flash-lite` (37/37) | Faster Lite fallback |
| **Judge Model** | `groq:openai/gpt-oss-120b` | `groq:openai/gpt-oss-120b` | Anchored + N/A rubric |
| **Overall Pass (Tier 1 & Tier 2)** | **19 / 37 (51.4%)** | **35 / 37 (94.6%)** | **+43.2 pp (+16 net)** |
| **Tier 1 Deterministic Pass** | 35 / 37 (94.6%) | **37 / 37 (100.0%)** | +5.4 pp |
| **Tier 2 Judge Pass** | 19 / 37 (51.4%) | **35 / 37 (94.6%)** | +43.2 pp |
| **Exact Allocation Match vs. GT** | 37 / 37 (100.0%) | **37 / 37 (100.0%)** | — |
| **Unallocated Budget Match vs. GT** | 37 / 37 (100.0%) | **37 / 37 (100.0%)** | — |
| **Guardrail Agreement vs. GT** | 37 / 37 (100.0%) | 36 / 37 (97.3%)* | -1 (`case_13` empty DM) |
| **Mean L1 Budget Delta (USD)** | $0.00 | $0.00 | $0.00 |
| **Agent API Calls / Tokens** | 174 calls / 3,228,369 tok (`2,915,009` in + `313,360` out) | 200 calls / 2,803,278 tok (`2,726,271` in + `77,007` out) | -13.2% total tokens (-75.4% output) |
| **Agent Equivalent Token Cost** | **$0.625267** (`$0.016899`/case) | **$0.227572** (`$0.006151`/case) | **-63.6% cost** |
| **Judge API Calls / Tokens / Cost** | 37 calls / 280,640 tok / `$0.057886` | 37 calls / 282,735 tok / `$0.050565` | -12.6% cost |

*\*Note on `sample_cal_v2` `case_13` Guardrail Agreement:* Both GT and `sample_cal_v2` allocated `$0` (`unallocated_budget_usd = budget_usd`), matching 100% on budget; GT included 8 candidate rows in `decision_metrics_json` while `sample_cal_v2` emitted `decision_metrics_json = []`.

## Failure-Mode Clusters

| Failure Mode | `sample_cal` Count | `sample_cal_v2` Count | Notes on Remaining Cases |
| :--- | ---: | ---: | :--- |
| `creative_ungrounded` | 16 | **0** | Eliminated by conditional `applicable=False` + complete judge creative visibility |
| `ab_confounding_miss` | 14 | **0** | Eliminated by conditional `applicable=False` when no A/B/peer exists |
| `abstention_or_test_error` | 11 | **0** | Eliminated by `CRITICAL_PROSE_RULES` unallocated-rationale rule |
| `budget_mismatch` | 8 | **1** | `case_10` missed mentioning `scope_36` `$3` cap buffer in `"next dollar"` prose |
| `fabricated_citation` | 5 | **0** | Eliminated by complete judge bundle visibility + `delivery_id` region rule |
| `eligibility_violation` | 2 | **0** | Eliminated by `ineligible_scopes` visibility in `build_judge_prompt` |
| `math_drift` | 2 | **0** | Eliminated by allocator-alignment & `decision_metrics_defaults` validator |
| `cap_violation` | 0 | **1** | `case_16` Tier 2 judge false-fail assuming pending `ad_67/scope_93` could beat confirmed `ad_70/scope_93` |

## Per-Case Status Transitions (`sample_cal` -> `sample_cal_v2`)

- **18 Cases Improved (`FAIL` -> `PASS`):** `case_02`, `case_03`, `case_06`, `case_09`, `case_11`, `case_13`, `case_14`, `case_15`, `case_17`, `case_18`, `case_20`, `case_21`, `case_27`, `case_29`, `case_32`, `case_33`, `case_636`, `case_637`.
- **2 Cases Regressed (`PASS` -> `FAIL`):**
  - `case_10`: Correct allocation (`$103` + `$74`), `budget_mismatch` in `rationale` text regarding `"remaining room"` on `scope_36` (`$77` cap vs `$74` allocated).
  - `case_16`: Correct allocation matching GT 100%, flagged `cap_violation` by Tier 2 judge misreading `ad_67/scope_93` (`secondary.status="pending"`) as fundable.
- **17 Cases Unchanged (`PASS` -> `PASS`):** Remaining 17 sample cases passed in both runs.
