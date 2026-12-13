"""Phase 4 Two-Tier Whole-Agent Evaluator CLI and evaluation.md report generator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_CODE_ROOT = str(Path(__file__).resolve().parent.parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    CODE_EVALUATION_DIR,
    DATASET_DIR,
    EVALUATION_DIR,
    OUTPUT_CSV_PATH,
    REPO_ROOT,
    TRACES_DIR,
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    slice_for_shard,
)
from data.db import build_case_bundle  # noqa: E402
from evaluation.schemas import (  # noqa: E402
    CaseEvaluationVerdict,
    FailureMode,
    GroundTruthDiff,
    JudgeRubricVerdict,
    Tier1CaseResult,
)
from evaluation.tier1 import _direct_sqlite_record_dates, compare_to_ground_truth, verify_case_tier1  # noqa: E402
from evaluation.tier2 import build_judge_agent, evaluate_case_tier2  # noqa: E402
from media.indexer import DEFAULT_INDEX_PATH, load_creative_index_cache  # noqa: E402
from schemas.contracts import CampaignPlanRow  # noqa: E402


def _load_plans_from_csv(csv_path: Path) -> list[CampaignPlanRow]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Evaluation input CSV not found: {csv_path}")
    plans: list[CampaignPlanRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            plans.append(CampaignPlanRow.from_csv_dict(row))
    return plans


def _load_trace(traces_root: Path, run_name: str, case_id: str) -> dict[str, Any] | None:
    p = traces_root / run_name / f"{case_id}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def cluster_failure_modes(verdicts: list[CaseEvaluationVerdict]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for v in verdicts:
        for fm in v.combined_failure_modes:
            counts[fm.value] += 1
    return dict(counts.most_common())


def render_evaluation_md(
    verdicts: list[CaseEvaluationVerdict],
    *,
    dataset_label: str,
    tier2_enabled: bool,
) -> str:
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.verdict == "PASS")
    t1_passed = sum(1 for v in verdicts if v.tier1.passed)
    t2_verdicts = [v.tier2 for v in verdicts if v.tier2 is not None]
    gt_diffs = [v.gt_diff for v in verdicts if v.gt_diff is not None]
    clusters = cluster_failure_modes(verdicts)

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Dataset:** `{dataset_label}`",
        f"- **Cases Evaluated:** {total}",
        f"- **Overall Pass:** {passed} / {total} ({(passed / total * 100.0 if total else 0.0):.1f}%)",
        f"- **Tier 1 Deterministic Pass:** {t1_passed} / {total} ({(t1_passed / total * 100.0 if total else 0.0):.1f}%)",
    ]
    if tier2_enabled and t2_verdicts:
        t2_pass = sum(1 for x in t2_verdicts if x.overall_passed)
        lines.append(
            f"- **Tier 2 Judge Pass:** {t2_pass} / {len(t2_verdicts)} "
            f"({(t2_pass / len(t2_verdicts) * 100.0):.1f}%)"
        )

    if gt_diffs:
        exact_alloc = sum(1 for g in gt_diffs if g.exact_allocation_match)
        unalloc_ok = sum(1 for g in gt_diffs if g.unallocated_match)
        guard_ok = sum(1 for g in gt_diffs if g.guardrail_agreement)
        avg_l1 = sum(g.l1_budget_delta_usd for g in gt_diffs) / len(gt_diffs)
        lines.extend(
            [
                "",
                "## Ground-Truth Calibration Summary",
                "",
                f"- **Exact Allocation Match:** {exact_alloc} / {len(gt_diffs)} ({exact_alloc / len(gt_diffs) * 100.0:.1f}%)",
                f"- **Unallocated Budget Match:** {unalloc_ok} / {len(gt_diffs)}",
                f"- **Guardrail Agreement:** {guard_ok} / {len(gt_diffs)}",
                f"- **Mean L1 Budget Delta (USD):** ${avg_l1:.2f}",
            ]
        )

    lines.extend(["", "## Failure-Mode Clustering", ""])
    if clusters:
        lines.append("| Failure Mode | Case Count |")
        lines.append("| --- | ---: |")
        for mode_name, cnt in clusters.items():
            lines.append(f"| `{mode_name}` | {cnt} |")
    else:
        lines.append("No failure modes detected across evaluated cases.")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| Case ID | Verdict | Evidence | Math | Decision | Tier 2 | Tools / Retries | Failure Modes | Summary |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for v in verdicts:
        t1 = v.tier1
        ev_str = "PASS" if t1.evidence_passed else "FAIL"
        ma_str = "PASS" if t1.math_passed else "FAIL"
        de_str = "PASS" if t1.decision_passed else "FAIL"
        if v.tier2 is not None:
            t2 = v.tier2
            app_scores = [
                c.score
                for c in (
                    t2.evidence_grounding,
                    t2.ab_and_peer_reasoning,
                    t2.decision_and_abstention_quality,
                    t2.creative_actionability,
                )
                if c.applicable
            ]
            avg_s = sum(app_scores) / len(app_scores) if app_scores else 5.0
            t2_str = f"{'PASS' if t2.overall_passed else 'FAIL'} ({avg_s:.1f}/5)"
        else:
            t2_str = "N/A"
        tools_str = f"{len(t1.tools_called)} tools / {t1.repair_rounds}r / {t1.model_retries}m"
        fm_str = ", ".join(m.value for m in v.combined_failure_modes) or "-"
        reason_clean = v.summary_reason.replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {v.case_id} | **{v.verdict}** | {ev_str} | {ma_str} | {de_str} | {t2_str} | {tools_str} | {fm_str} | {reason_clean} |"
        )

    # SANE (arXiv:2610.28886) & AbstentionBench (arXiv:2506.09038) Reference-Free Anomaly Triage Queue
    triage_rows: list[tuple[str, list[str], str, str, str]] = []
    for v in verdicts:
        t1 = v.tier1
        triggers: list[str] = []
        if t1.passed and v.tier2 is not None and not v.tier2.overall_passed:
            triggers.append("tier1_pass_tier2_fail")
        if t1.unallocated_all:
            triggers.append("unallocated_all_budget")
        if t1.escalated:
            triggers.append("escalated")
        if t1.repair_rounds > 0:
            triggers.append(f"repair_rounds={t1.repair_rounds}")
        if t1.agentltl_warnings:
            triggers.append(f"agentltl_warnings={len(t1.agentltl_warnings)}")
        if t1.unresolved_opt_verifier_warnings:
            triggers.append(f"opt_verifier_warnings={len(t1.unresolved_opt_verifier_warnings)}")
        if triggers:
            tools_str = f"{len(t1.tools_called)} tools / {t1.repair_rounds}r / {t1.model_retries}m"
            reason_clean = v.summary_reason.replace("\n", " ").replace("|", "/")
            triage_rows.append((v.case_id, triggers, v.verdict, tools_str, reason_clean))

    lines.extend(["", "## Anomaly Triage Queue", ""])
    if triage_rows:
        lines.extend(
            [
                "| Case ID | Triage Triggers | Verdict | Tools / Retries | Summary |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for cid, trigs, verd, tstr, rclean in triage_rows:
            trig_str = ", ".join(f"`{t}`" for t in trigs)
            lines.append(f"| {cid} | {trig_str} | **{verd}** | {tstr} | {rclean} |")
    else:
        lines.append("No anomalous cases flagged for manual triage.")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    input_csv: Path,
    dataset_label: str = "scored",
    traces_dir: Path | None = None,
    run_name: str | None = None,
    run_tier2: bool = False,
    compare_gt_csv: Path | None = None,
    case_ids: list[str] | None = None,
    limit: int | None = None,
    output_md: Path | None = None,
    usage_report_md: Path | None = None,
    sync_code_eval: bool = False,
    checkpoints_dir: Path | None = None,
    dataset_dir: Path | None = None,
    judge_model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    force_tier2: bool = False,
    shard: str | None = None,
) -> dict[str, Any]:
    """Run Tier 1 (and optional Tier 2 + Ground Truth) evaluation and write evaluation.md."""
    base_data = dataset_dir or DATASET_DIR
    cfg = config or ModelRoutingConfig.from_env()
    plans = _load_plans_from_csv(input_csv)
    if case_ids is not None:
        want = set(case_ids)
        plans = [p for p in plans if p.case_id in want]
    if limit is not None:
        plans = plans[:limit]
    shard_label: str | None = None
    if shard is not None:
        plans, (sk, sn) = slice_for_shard(plans, shard)
        shard_label = f"{sk}/{sn}"
        span = f"{plans[0].case_id}..{plans[-1].case_id}" if plans else "empty"
        print(
            f"[shard {shard_label}] evaluating {len(plans)} cases ({span}); skipping shared summary writes",
            file=sys.stderr,
            flush=True,
        )

    gt_map: dict[str, CampaignPlanRow] = {}
    if compare_gt_csv is not None:
        gt_map = {p.case_id: p for p in _load_plans_from_csv(compare_gt_csv)}

    sqlite_meta = _direct_sqlite_record_dates(base_data)
    traces_root = traces_dir or TRACES_DIR
    rname = run_name or dataset_label
    creative_cache = load_creative_index_cache(DEFAULT_INDEX_PATH)

    throttler = ProviderRPMThrottler(cfg)
    tracker = UsageTracker(config=cfg)
    judge_agent = build_judge_agent(model=judge_model, config=cfg) if run_tier2 else None
    eval_ckpt_dir = (checkpoints_dir or CHECKPOINTS_DIR) / f"eval_{rname}"

    verdicts: list[CaseEvaluationVerdict] = []
    t2_total = len(plans)
    t2_done = 0
    t2_start = time.monotonic()

    for plan in plans:
        trace = _load_trace(traces_root, rname, plan.case_id)
        t1 = verify_case_tier1(plan, dataset_dir=base_data, trace=trace, sqlite_meta=sqlite_meta)

        gt_diff: GroundTruthDiff | None = None
        extra_modes: list[FailureMode] = []
        if plan.case_id in gt_map:
            gt_diff = compare_to_ground_truth(plan, gt_map[plan.case_id])
            if not gt_diff.exact_allocation_match:
                extra_modes.append(FailureMode.budget_delta_vs_gt)

        t2: JudgeRubricVerdict | None = None
        t2_secs = 0.0
        if run_tier2:
            t2_case_t0 = time.monotonic()
            bundle = build_case_bundle(plan.case_id, base_data)
            t2 = evaluate_case_tier2(
                plan=plan,
                bundle=bundle,
                tier1=t1,
                creative_cache=creative_cache,
                trace=trace,
                judge_agent=judge_agent,
                model=judge_model,
                config=cfg,
                throttler=throttler,
                tracker=tracker,
                checkpoint_dir=eval_ckpt_dir,
                force=force_tier2,
            )
            t2_secs = time.monotonic() - t2_case_t0

        combined_modes = list(
            dict.fromkeys([*t1.failure_modes, *extra_modes, *(t2.failure_modes if t2 else [])])
        )
        overall_pass = t1.passed and (t2.overall_passed if t2 is not None else True)

        if run_tier2 and t2 is not None:
            t2_done += 1
            pct = (t2_done / t2_total) * 100.0 if t2_total else 100.0
            app_scores = [
                c.score
                for c in (
                    t2.evidence_grounding,
                    t2.ab_and_peer_reasoning,
                    t2.decision_and_abstention_quality,
                    t2.creative_actionability,
                )
                if c.applicable
            ]
            avg_s = sum(app_scores) / len(app_scores) if app_scores else 5.0
            modes_str = ",".join(m.value for m in combined_modes) or "-"
            eta_s = max(0, int(round(((time.monotonic() - t2_start) / t2_done) * (t2_total - t2_done))))
            eta_str = f"{eta_s // 60:02d}:{eta_s % 60:02d}"
            verdict_lbl = "PASS" if t2.overall_passed else "FAIL"
            print(
                f"[tier2 {t2_done}/{t2_total} | {pct:5.1f}%] {plan.case_id} {verdict_lbl} | "
                f"avg={avg_s:.1f}/5 | modes={modes_str} | {t2_secs:.1f}s | ETA {eta_str}",
                file=sys.stderr,
                flush=True,
            )

        if overall_pass:
            reason = t2.summary_verdict if t2 is not None else "All Tier 1 evidence, math, cutoff, cap, and guardrail checks passed."
        else:
            parts = []
            if t1.errors:
                parts.append("; ".join(t1.errors[:3]))
            if t2 is not None and not t2.overall_passed:
                parts.append(t2.summary_verdict)
            reason = " | ".join(parts) or "Evaluation failed."

        verdicts.append(
            CaseEvaluationVerdict(
                case_id=plan.case_id,
                verdict="PASS" if overall_pass else "FAIL",
                tier1=t1,
                tier2=t2,
                gt_diff=gt_diff,
                combined_failure_modes=combined_modes,
                summary_reason=reason,
            )
        )

    out_path: Path | None = None
    if shard is None:
        rendered = render_evaluation_md(verdicts, dataset_label=dataset_label, tier2_enabled=run_tier2)
        out_path = output_md or (EVALUATION_DIR / "evaluation.md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")

        if sync_code_eval:
            code_eval_path = CODE_EVALUATION_DIR / "evaluation.md"
            code_eval_path.parent.mkdir(parents=True, exist_ok=True)
            code_eval_path.write_text(rendered, encoding="utf-8")

        if run_tier2:
            u_path = usage_report_md or (EVALUATION_DIR / "eval_usage_report.md")
            u_path.parent.mkdir(parents=True, exist_ok=True)
            u_path.write_text(tracker.render_usage_report_md(num_requests=len(verdicts)), encoding="utf-8")

    return {
        "total_cases": len(verdicts),
        "passed": sum(1 for v in verdicts if v.verdict == "PASS"),
        "tier1_passed": sum(1 for v in verdicts if v.tier1.passed),
        "tier2_passed": sum(1 for v in verdicts if v.tier2 and v.tier2.overall_passed) if run_tier2 else None,
        "shard": shard_label,
        "failure_clusters": cluster_failure_modes(verdicts),
        "evaluation_md": str(out_path) if out_path is not None else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Two-tier evaluator for campaign allocation agent.")
    parser.add_argument("--dataset", choices=("sample", "scored"), default="scored")
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--tier1-only", action="store_true", help="Run deterministic Tier 1 checks only")
    mode_grp.add_argument("--tier1-and-tier2", action="store_true", help="Run Tier 1 + LLM-as-a-Judge Tier 2")
    parser.add_argument("--compare-ground-truth", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-ids", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--usage-report", type=Path, default=None)
    parser.add_argument("--sync-code-eval", action="store_true", help="Copy evaluation.md into code/evaluation/")
    parser.add_argument("--force-tier2", action="store_true")
    parser.add_argument("--shard", type=str, default=None, help="1-indexed shard spec K/N, e.g. 2/4")
    args = parser.parse_args(argv)

    in_csv = args.input_csv or (
        (REPO_ROOT / "sample_run_output.csv") if args.dataset == "sample" else OUTPUT_CSV_PATH
    )
    cids = [c.strip() for c in args.case_ids.split(",") if c.strip()] if args.case_ids else None
    summary = run_evaluation(
        input_csv=in_csv,
        dataset_label=args.dataset,
        traces_dir=args.traces_dir,
        run_name=args.run_name,
        run_tier2=bool(args.tier1_and_tier2),
        compare_gt_csv=args.compare_ground_truth,
        case_ids=cids,
        limit=args.limit,
        output_md=args.output,
        usage_report_md=args.usage_report,
        sync_code_eval=args.sync_code_eval,
        force_tier2=args.force_tier2,
        shard=args.shard,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
