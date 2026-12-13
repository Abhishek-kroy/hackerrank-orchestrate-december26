# Token Usage and Cost Report

Consolidated token usage, API call counts, and list-rate equivalent USD cost across Phases 2–4 (measured directly from persisted `creative_index.json`, `traces/scored/`, `checkpoints/scored/`, and `checkpoints/eval_scored/` artifacts).

## Combined Persisted Totals (Phases 3 & 4)

- **Scored Requests:** 500
- **Persisted Model Calls:** 2,332 (`1,831` Agent + `501` Tier 2 Judge)
- **Total Input Tokens:** 20,270,716 (`17,540,233` Agent + `2,730,483` Judge)
- **Total Output Tokens:** 1,328,935 (`1,125,618` Agent + `203,317` Judge)
- **Total Tokens:** 21,599,651 (`18,665,851` Agent + `2,933,800` Judge)
- **Estimated Combined Cost (USD):** $1.918984 (`$1.653203` Agent + `$0.265781` Judge; Free Tier list-rate equivalent estimates)

---

## Phase 2: Multimodal Media Indexing (`221 / 221` Ads)

- **Ads Indexed (`code/media/creative_index.json`):** 221 / 221 (`115` image, `6` carousel, `92` video, `8` deterministic `text_only`)
- **Zero-Call Deterministic Entries:** 8 `text_only` ads (`0` VLM calls)
- **Deduplicated VLM Batch Calls:** 114 unique `(media_files, segment_bounds)` signatures covering the 213 media ads across 88 media files (live `inspect_media_detail_tool` fallback was also invoked `6` times inside Phase 3 traces)
- **Token/Cost Logging Note:** Batch `media/indexer.py` printed its runtime summary to stdout and did not persist per-call token metadata inside `creative_index.json` (0 usage keys stored on disk), so Phase 2 batch VLM token totals are omitted here rather than estimated.

---

## Phase 3: Scored Agent Run (`500` Cases, `traces/scored/`)

- **Requests in Run:** 500 (includes the surgical 29-case re-run: `118` calls, `1,147,163` tokens, `$0.102913` eq. cost)
- **Total Model Calls:** 1,831
- **Total Input Tokens:** 17,540,233
- **Total Output Tokens:** 1,125,618
- **Total Tokens:** 18,665,851
- **Average Tokens per Request:** 37,331.70
- **Estimated Total Cost (USD):** $1.653203
- **Estimated Cost per Request (USD):** $0.003306

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| google | gemini-3.1-flash-lite | 1812 | 17,369,198 | 1,106,854 | 18,476,052 | $1.634746 |
| google | gemini-3.5-flash-lite | 19 | 171,035 | 18,764 | 189,799 | $0.018457 |

---

## Phase 4: Tier 2 Judge Evaluation (`500` Cases, `checkpoints/eval_scored/`)

- **Requests Evaluated:** 500 (includes the surgical 29-case re-judge: `29` calls, `157,262` tokens, `$0.014819` eq. cost)
- **Total Model Calls:** 501
- **Total Input Tokens:** 2,730,483
- **Total Output Tokens:** 203,317
- **Total Tokens:** 2,933,800
- **Average Tokens per Request:** 5,867.60
- **Estimated Total Cost (USD):** $0.265781
- **Estimated Cost per Request (USD):** $0.000532

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| google | gemini-3.5-flash-lite | 501 | 2,730,483 | 203,317 | 2,933,800 | $0.265781 |
