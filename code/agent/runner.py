"""Checkpointed batch runner and deterministic output.csv writer."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_CODE_ROOT = str(Path(__file__).resolve().parent.parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from agent.orchestrator import DEFAULT_TRACES_DIR, solve_case  # noqa: E402
from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    CODE_DIR,
    CODE_EVALUATION_DIR,
    DATASET_DIR,
    EVALUATION_DIR,
    OUTPUT_CSV_PATH,
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    slice_for_shard,
)
from data.db import build_case_bundle  # noqa: E402
from math_engine.allocator import verify_plan_tier1  # noqa: E402
from media.indexer import DEFAULT_INDEX_PATH, MediaInspectorBackend, load_creative_index_cache  # noqa: E402
from schemas.contracts import OUTPUT_CSV_COLUMNS, CampaignPlanRow, format_unallocated_budget  # noqa: E402

DEFAULT_CHECKPOINTS_DIR = CHECKPOINTS_DIR


def load_dataset_case_ids(dataset: str, dataset_dir: Path | None = None) -> list[str]:
    base = dataset_dir or DATASET_DIR
    fname = "sample_marketing_requests.csv" if dataset == "sample" else "marketing_requests.csv"
    with (base / fname).open("r", encoding="utf-8", newline="") as f:
        return [r["case_id"] for r in csv.DictReader(f)]


def write_output_csv(plans: list[CampaignPlanRow], output_path: Path) -> None:
    """Write deterministic UTF-8 LF output.csv matching the 8-column contract."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_dict())
    tmp_path.replace(output_path)


def _load_valid_checkpoint(
    ckpt_path: Path,
    case_id: str,
    dataset_dir: Path,
) -> tuple[CampaignPlanRow, dict[str, Any]] | None:
    if not ckpt_path.is_file():
        return None
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        plan = CampaignPlanRow.model_validate(raw["plan"] if "plan" in raw else raw)
        bundle = build_case_bundle(case_id, dataset_dir)
        errors = verify_plan_tier1(plan, bundle)
        if errors:
            return None
        return plan, raw
    except Exception:  # noqa: BLE001
        return None


def _save_checkpoint(ckpt_path: Path, plan: CampaignPlanRow, trace: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    payload = {
        "case_id": plan.case_id,
        "plan": plan.model_dump(mode="json"),
        "usage": trace.get("usage", {}),
        "model": trace.get("model", ""),
    }
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(ckpt_path)


def run_batch(
    *,
    dataset: str = "scored",
    case_ids: list[str] | None = None,
    limit: int | None = None,
    run_name: str | None = None,
    workers: int = 1,
    force: bool = False,
    output_path: Path | None = None,
    usage_report_path: Path | None = None,
    checkpoints_dir: Path | None = None,
    traces_dir: Path | None = None,
    dataset_dir: Path | None = None,
    model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    media_backend: MediaInspectorBackend | None = None,
    sync_code_eval: bool = False,
    shard: str | None = None,
) -> dict[str, Any]:
    """Run the campaign agent with per-case disk checkpointing and deterministic CSV output."""
    cfg = config or ModelRoutingConfig.from_env()
    base_data = dataset_dir or DATASET_DIR
    rname = run_name or dataset
    ckpt_root = (checkpoints_dir or DEFAULT_CHECKPOINTS_DIR) / rname
    trace_root = traces_dir or DEFAULT_TRACES_DIR

    ordered_ids = case_ids if case_ids is not None else load_dataset_case_ids(dataset, base_data)
    if limit is not None:
        ordered_ids = ordered_ids[:limit]
    shard_label: str | None = None
    if shard is not None:
        ordered_ids, (sk, sn) = slice_for_shard(ordered_ids, shard)
        shard_label = f"{sk}/{sn}"
        span = f"{ordered_ids[0]}..{ordered_ids[-1]}" if ordered_ids else "empty"
        print(
            f"[shard {shard_label}] running {len(ordered_ids)} cases ({span}); skipping shared summary writes",
            file=sys.stderr,
            flush=True,
        )

    creative_cache = load_creative_index_cache(DEFAULT_INDEX_PATH)
    throttler = ProviderRPMThrottler(cfg)
    tracker = UsageTracker(config=cfg)

    plans_by_id: dict[str, CampaignPlanRow] = {}
    skipped_from_ckpt = 0
    executed_live = 0
    to_run: list[str] = []
    total_cases = len(ordered_ids)
    progress_lock = threading.Lock()

    for cid in ordered_ids:
        ckpt_file = ckpt_root / f"{cid}.json"
        if not force:
            loaded = _load_valid_checkpoint(ckpt_file, cid, base_data)
            if loaded is not None:
                cached_plan, raw_ckpt = loaded
                plans_by_id[cid] = cached_plan
                skipped_from_ckpt += 1
                ck_usage = raw_ckpt.get("usage") or {}
                ck_model = raw_ckpt.get("model") or cfg.agent_model
                if ck_usage:
                    tracker.record(
                        ck_model,
                        input_tokens=int(ck_usage.get("input_tokens", 0) or 0),
                        output_tokens=int(ck_usage.get("output_tokens", 0) or 0),
                        case_id=cid,
                        calls=int(ck_usage.get("requests", 1) or 1),
                    )
                pct = (skipped_from_ckpt / total_cases) * 100.0 if total_cases else 100.0
                print(
                    f"[{skipped_from_ckpt}/{total_cases} | {pct:5.1f}%] {cid} CACHED",
                    file=sys.stderr,
                    flush=True,
                )
                continue
        to_run.append(cid)

    completed = skipped_from_ckpt
    failed = 0
    executed_done = 0
    exec_start = time.monotonic()

    def _format_eta(secs: float) -> str:
        s = max(0, int(round(secs)))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _process_one(cid: str) -> tuple[str, CampaignPlanRow]:
        nonlocal completed, failed, executed_done
        t0 = time.monotonic()
        try:
            plan, trace = solve_case(
                cid,
                model=model,
                config=cfg,
                throttler=throttler,
                tracker=tracker,
                media_backend=media_backend,
                creative_cache=creative_cache,
                dataset_dir=base_data,
                traces_dir=trace_root,
                run_name=rname,
            )
            _save_checkpoint(ckpt_root / f"{cid}.json", plan, trace)
        except Exception as exc:
            with progress_lock:
                failed += 1
                executed_done += 1
                done_so_far = completed + failed
                pct = (done_so_far / total_cases) * 100.0 if total_cases else 100.0
                short_msg = " ".join(str(exc).splitlines())[:160]
                print(
                    f"[{done_so_far}/{total_cases} | {pct:5.1f}%] {cid} ERROR | {type(exc).__name__}: {short_msg}",
                    file=sys.stderr,
                    flush=True,
                )
            raise

        case_secs = time.monotonic() - t0
        with progress_lock:
            completed += 1
            executed_done += 1
            done_so_far = completed + failed
            pct = (done_so_far / total_cases) * 100.0 if total_cases else 100.0
            elapsed_exec = max(0.001, time.monotonic() - exec_start)
            remaining = max(0, len(to_run) - executed_done)
            eta_str = _format_eta((elapsed_exec / executed_done) * remaining)
            n_tools = len(trace.get("tool_trace") or [])
            unalloc_str = format_unallocated_budget(plan.unallocated_budget_usd)
            used_model = trace.get("model") or cfg.agent_model
            print(
                f"[{done_so_far}/{total_cases} | {pct:5.1f}%] {cid} OK | {case_secs:.1f}s | "
                f"tools={n_tools} | unalloc=${unalloc_str} | {used_model} | ETA {eta_str}",
                file=sys.stderr,
                flush=True,
            )
        return cid, plan

    if workers <= 1:
        for cid in to_run:
            _, plan = _process_one(cid)
            plans_by_id[cid] = plan
            executed_live += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_process_one, cid): cid for cid in to_run}
            for fut in as_completed(futs):
                cid, plan = fut.result()
                plans_by_id[cid] = plan
                executed_live += 1

    ordered_plans = [plans_by_id[cid] for cid in ordered_ids]
    out_csv: Path | None = None
    if shard is None:
        out_csv = output_path or (OUTPUT_CSV_PATH if dataset == "scored" else CODE_DIR.parent / "sample_run_output.csv")
        write_output_csv(ordered_plans, out_csv)

        if usage_report_path is not None or dataset == "scored":
            rep_path = usage_report_path or (EVALUATION_DIR / "usage_report.md")
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rendered_usage = tracker.render_usage_report_md(num_requests=len(ordered_plans))
            rep_path.write_text(rendered_usage, encoding="utf-8")
            if sync_code_eval:
                code_rep = CODE_EVALUATION_DIR / "usage_report.md"
                code_rep.parent.mkdir(parents=True, exist_ok=True)
                code_rep.write_text(rendered_usage, encoding="utf-8")

    return {
        "total_cases": len(ordered_plans),
        "skipped_from_checkpoint": skipped_from_ckpt,
        "executed": executed_live,
        "shard": shard_label,
        "output_csv": str(out_csv) if out_csv is not None else None,
        "checkpoints_dir": str(ckpt_root),
        "traces_dir": str(trace_root / rname),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run campaign budget allocation agent.")
    parser.add_argument("--dataset", choices=("sample", "scored"), default="scored")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case_ids")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--usage-report", type=Path, default=None)
    parser.add_argument("--sync-code-eval", action="store_true", help="Also copy usage_report.md into code/evaluation/")
    parser.add_argument("--shard", type=str, default=None, help="1-indexed shard spec K/N, e.g. 2/4")
    args = parser.parse_args(argv)

    cids = [c.strip() for c in args.case_ids.split(",") if c.strip()] if args.case_ids else None
    summary = run_batch(
        dataset=args.dataset,
        case_ids=cids,
        limit=args.limit,
        run_name=args.run_name,
        workers=args.workers,
        force=args.force,
        output_path=args.output,
        usage_report_path=args.usage_report,
        sync_code_eval=args.sync_code_eval,
        shard=args.shard,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
