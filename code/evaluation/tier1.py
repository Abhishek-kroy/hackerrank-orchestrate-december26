"""Tier 1 deterministic output, cutoff, math, trajectory, and ground-truth verifier."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from data.db import build_case_bundle
from evaluation.schemas import FailureMode, GroundTruthDiff, Tier1CaseResult
from math_engine.allocator import build_candidates_from_bundle
from schemas.contracts import CampaignPlanRow, ExtractedCaseConstraints, MetricStatus


def _direct_sqlite_record_dates(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    """Load authoritative record existence and date metadata directly from SQLite."""
    conn = sqlite3.connect(":memory:")
    for db in (
        "case_scopes",
        "ads",
        "ad_limits",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
    ):
        conn.execute(f"ATTACH DATABASE '{(dataset_dir / f'{db}.sqlite').as_posix()}' AS {db}_db")

    meta: dict[str, dict[str, Any]] = {}
    try:
        for (sid,) in conn.execute("SELECT scope_id FROM case_scopes_db.case_scopes"):
            meta[sid] = {"table": "case_scopes"}
        for (aid,) in conn.execute("SELECT ad_id FROM ads_db.ads"):
            meta[aid] = {"table": "ads"}
        for lid, eff, rep in conn.execute("SELECT limit_id, effective_on, reported_on FROM ad_limits_db.ad_limits"):
            meta[lid] = {"table": "ad_limits", "effective_on": eff, "reported_on": rep}
        for did, ddate in conn.execute("SELECT delivery_id, delivery_date FROM delivery_report_db.delivery_report"):
            meta[did] = {"table": "delivery_report", "delivery_date": ddate}
        for rid, rep in conn.execute("SELECT report_id, reported_on FROM outcome_reports_db.outcome_reports"):
            meta[rid] = {"table": "outcome_reports", "reported_on": rep}
        for rid, rep in conn.execute("SELECT report_id, reported_on FROM secondary_reports_db.secondary_reports"):
            meta[rid] = {"table": "secondary_reports", "reported_on": rep}
        for (cid,) in conn.execute("SELECT DISTINCT comparison_id FROM ab_tests_db.ab_tests"):
            # Use max reported_on across arms for the comparison
            max_rep = conn.execute(
                "SELECT MAX(reported_on) FROM ab_tests_db.ab_tests WHERE comparison_id = ?",
                (cid,),
            ).fetchone()[0]
            meta[cid] = {"table": "ab_tests", "reported_on": max_rep}
        for sid, rep in conn.execute(
            "SELECT segment_report_id, reported_on FROM video_segment_metrics_db.video_segment_metrics"
        ):
            meta[sid] = {"table": "video_segment_metrics", "reported_on": rep}
    finally:
        conn.close()
    return meta


def _collect_bundle_known_ids(bundle: dict[str, Any]) -> set[str]:
    known: set[str] = {bundle["case_id"]}
    for s in bundle["eligible_scopes"] + bundle["ineligible_scopes"]:
        known.add(s["scope_id"])
    for aid in bundle["ads"]:
        known.add(aid)
    for lim in bundle["active_ad_limits"] + bundle["scheduled_future_limits"]:
        known.add(lim["limit_id"])
    for d in bundle["deliveries"]:
        known.add(d["delivery_id"])
        for o in d["outcomes"] + d["funnels"]:
            known.add(o["report_id"])
        for sr in d["secondary_reports"]:
            known.add(sr["report_id"])
        for vs in d["video_segments"]:
            known.add(vs["segment_report_id"])
    for cid in bundle["ab_tests"]:
        known.add(cid)
    for pd in bundle["peer_evidence"]:
        known.add(pd["delivery_id"])
        known.add(pd["ad_id"])
        known.add(pd["scope_id"])
        for o in pd["outcomes"] + pd["funnels"]:
            known.add(o["report_id"])
        for sr in pd["secondary_reports"]:
            known.add(sr["report_id"])
    return known


def _inspect_trajectory(
    trace: dict[str, Any] | None,
    plan: CampaignPlanRow,
    bundle: dict[str, Any],
) -> tuple[
    list[str],
    int,
    int,
    list[str],
    list[FailureMode],
    list[str],
    list[str],
    bool,
    ExtractedCaseConstraints | None,
]:
    """Inspect agent trajectory JSON for tool coverage, AgentLTL ordering, repair loops, and Opt-Verifier warnings."""
    if trace is None:
        return [], 0, 0, [], [], [], [], False, None

    errors: list[str] = []
    modes: list[FailureMode] = []
    agentltl_warnings: list[str] = []
    tool_trace = trace.get("tool_trace") or []
    tools_called = [str(t.get("tool")) for t in tool_trace if t.get("tool")]

    # Also inspect raw messages for tool-call parts & ModelRetry parts
    model_retries = 0
    for msg in trace.get("messages") or []:
        for part in msg.get("parts") or []:
            pkind = part.get("part_kind")
            if pkind == "tool-call":
                tname = part.get("tool_name")
                if tname and tname not in ("final_result",) and tname not in tools_called:
                    tools_called.append(tname)
            elif pkind == "retry-prompt":
                model_retries += 1

    repair_rounds = int(trace.get("repair_rounds") or 0)
    escalated = bool(trace.get("escalated"))

    if "run_allocator_tool" not in tools_called:
        errors.append("Trajectory missed run_allocator_tool (deterministic allocation/candidate check required for every case).")
        modes.append(FailureMode.missing_trajectory_tool)
    if "simulate_allocation_and_test" not in tools_called:
        errors.append("Trajectory missed simulate_allocation_and_test self-check before finalizing.")
        modes.append(FailureMode.missing_trajectory_tool)

    # AgentLTL (arXiv:2607.02599) & Invariant-Aware Harness (arXiv:2611.20595) procedural checks (non-breaking)
    if "run_allocator_tool" in tools_called and "simulate_allocation_and_test" in tools_called:
        first_alloc = tools_called.index("run_allocator_tool")
        last_sim = len(tools_called) - 1 - tools_called[::-1].index("simulate_allocation_and_test")
        if first_alloc > last_sim:
            agentltl_warnings.append(
                "AgentLTL ordering: run_allocator_tool was not called before simulate_allocation_and_test."
            )

    req_q = str(bundle.get("request", {}).get("question") or "")
    ab_tests = bundle.get("ab_tests") or {}
    if ab_tests:
        ab_referenced = (
            bool(plan.comparisons_json)
            or any(r.source_id in ab_tests for r in plan.evidence_refs_json)
            or bool(re.search(r"\b(?:a/?b|test|arm|pool|variant|confound)\b", req_q, re.I))
        )
        if ab_referenced and "run_cohort_and_test_math_tool" not in tools_called:
            agentltl_warnings.append(
                "AgentLTL coverage: ab_tests present and referenced, but run_cohort_and_test_math_tool was not called."
            )

    if bundle.get("peer_evidence") and re.search(r"\b(?:peer|benchmark)\b", req_q, re.I):
        if "get_peer_evidence_tool" not in tools_called:
            agentltl_warnings.append(
                "AgentLTL coverage: peer_evidence exists and question asks about peers, but get_peer_evidence_tool was not called."
            )

    last_sim_entry = next(
        (t for t in reversed(tool_trace) if t.get("tool") == "simulate_allocation_and_test"),
        None,
    )
    unresolved_opt_warnings: list[str] = []
    if last_sim_entry and isinstance(last_sim_entry.get("result"), dict):
        unresolved_opt_warnings = [str(w) for w in (last_sim_entry["result"].get("warnings") or []) if w]

    trace_constraints: ExtractedCaseConstraints | None = None
    last_alloc_entry = next(
        (
            t
            for t in reversed(tool_trace)
            if t.get("tool") == "run_allocator_tool"
            and isinstance(t.get("args"), dict)
            and isinstance(t["args"].get("constraints"), dict)
        ),
        None,
    )
    if last_alloc_entry is not None:
        try:
            trace_constraints = ExtractedCaseConstraints.model_validate(last_alloc_entry["args"]["constraints"])
        except Exception:  # noqa: BLE001
            trace_constraints = None

    return (
        tools_called,
        repair_rounds,
        model_retries,
        errors,
        modes,
        agentltl_warnings,
        unresolved_opt_warnings,
        escalated,
        trace_constraints,
    )


def verify_case_tier1(
    plan: CampaignPlanRow,
    *,
    dataset_dir: Path | None = None,
    trace: dict[str, Any] | None = None,
    sqlite_meta: dict[str, dict[str, Any]] | None = None,
) -> Tier1CaseResult:
    """Run complete deterministic Tier 1 checks across Decision, Evidence, and Math pillars."""
    base = dataset_dir or DATASET_DIR
    bundle = build_case_bundle(plan.case_id, base)
    req = bundle["request"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    meta = sqlite_meta if sqlite_meta is not None else _direct_sqlite_record_dates(base)

    errors: list[str] = []
    warnings: list[str] = []
    modes: list[FailureMode] = []

    decision_ok = True
    evidence_ok = True
    math_ok = True

    # 1. Budget reconciliation
    try:
        plan.validate_budget_reconciliation(budget)
    except ValueError as exc:
        decision_ok = False
        errors.append(str(exc))
        modes.append(FailureMode.budget_mismatch)

    eligible_scope_map = {s["scope_id"]: s for s in bundle["eligible_scopes"]}
    all_scope_map = {s["scope_id"]: s for s in bundle["eligible_scopes"] + bundle["ineligible_scopes"]}
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in bundle["active_ad_limits"]}
    future_limit_ids = {l["limit_id"] for l in bundle["scheduled_future_limits"]}
    dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}
    ads_map = bundle["ads"]

    # 2. Allocation checks: eligibility, peer exclusion, active caps, secondary guardrails
    scope_totals: dict[str, int] = {}
    for alloc in plan.allocations_json:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        amt = alloc.allocation_usd

        if aid in ads_map and ads_map[aid].get("ad_source") == "peer":
            decision_ok = False
            errors.append(f"Peer ad '{aid}' cannot be allocated budget.")
            modes.append(FailureMode.peer_allocated)

        if sid not in eligible_scope_map:
            decision_ok = False
            if sid in meta and sid not in all_scope_map:
                errors.append(f"Allocation ({aid}, {sid}) uses non-case/peer scope.")
                modes.append(FailureMode.peer_allocated)
            else:
                errors.append(f"Allocation ({aid}, {sid}) uses ineligible or unknown scope.")
                modes.append(FailureMode.eligibility_violation)
            continue

        scope_totals[sid] = scope_totals.get(sid, 0) + amt

        lim = active_limit_map.get((sid, aid))
        if lim is not None and lim.get("max_spend_usd") is not None:
            if amt > float(lim["max_spend_usd"]) + 1e-6:
                decision_ok = False
                errors.append(
                    f"Allocation ({aid}, {sid})=${amt} exceeds active ad_limit ${lim['max_spend_usd']} ({lim['limit_id']})."
                )
                modes.append(FailureMode.cap_violation)
                # Check if a future scheduled limit exists with a higher cap
                if any(
                    fl["scope_id"] == sid and fl["ad_id"] == aid and float(fl.get("max_spend_usd") or 0) >= amt
                    for fl in bundle["scheduled_future_limits"]
                ):
                    modes.append(FailureMode.future_limit_used)

        dm = dm_map.get((aid, sid))
        if dm is not None:
            if dm.secondary.status != MetricStatus.confirmed or dm.secondary.meets_limit is not True:
                decision_ok = False
                errors.append(
                    f"Allocation ({aid}, {sid}) lacks confirmed passing secondary guardrail "
                    f"(status={dm.secondary.status.value}, meets_limit={dm.secondary.meets_limit})."
                )
                modes.append(FailureMode.guardrail_violation)

    for sid, tot in scope_totals.items():
        scap = eligible_scope_map[sid].get("max_spend_usd")
        if scap is not None and tot > float(scap) + 1e-6:
            decision_ok = False
            errors.append(f"Scope {sid} total spend ${tot} exceeds scope cap ${scap}.")
            modes.append(FailureMode.cap_violation)

    # 3. Direct SQLite cutoff & existence audit for every citation in evidence_refs_json
    known_ids = _collect_bundle_known_ids(bundle)
    for ref in plan.evidence_refs_json:
        sid = ref.source_id
        if sid != plan.case_id and sid not in meta:
            evidence_ok = False
            errors.append(f"Citation '{sid}' does not exist in SQLite/dataset.")
            modes.append(FailureMode.fabricated_citation)
            continue

        rec = meta.get(sid)
        if rec:
            if rec.get("reported_on") and rec["reported_on"] > as_of:
                evidence_ok = False
                errors.append(f"Citation '{sid}' violates as_of cutoff (reported_on={rec['reported_on']} > {as_of}).")
                modes.append(FailureMode.cutoff_violation)
            if rec.get("delivery_date") and rec["delivery_date"] > as_of:
                evidence_ok = False
                errors.append(f"Citation '{sid}' violates as_of cutoff (delivery_date={rec['delivery_date']} > {as_of}).")
                modes.append(FailureMode.cutoff_violation)
            if rec["table"] == "ad_limits" and rec.get("effective_on") and rec["effective_on"] > as_of:
                # Future-scheduled limit can only be referenced as future metadata if not applied as active cap
                if sid in future_limit_ids:
                    warnings.append(f"Citation '{sid}' references future-scheduled ad_limit effective {rec['effective_on']}.")
                else:
                    evidence_ok = False
                    errors.append(f"Citation '{sid}' uses future ad_limit effective {rec['effective_on']} > {as_of}.")
                    modes.append(FailureMode.future_limit_used)

        if sid not in known_ids:
            evidence_ok = False
            errors.append(f"Citation '{sid}' is outside this case's retrieved bundle/peer evidence.")
            modes.append(FailureMode.fabricated_citation)

    for cr in plan.creative_recommendations_json:
        if cr.source_id and cr.source_id not in known_ids:
            evidence_ok = False
            errors.append(f"creative_recommendations_json source_id '{cr.source_id}' is not a valid bundle ID.")
            modes.append(FailureMode.fabricated_citation)

    # 4. Trajectory & tool-coverage audit (run early so trace constraints hydrate net_value verification)
    (
        tools_called,
        repair_rounds,
        model_retries,
        traj_errs,
        traj_modes,
        agentltl_warnings,
        unresolved_opt_warnings,
        escalated,
        trace_constraints,
    ) = _inspect_trajectory(trace, plan, bundle)
    if traj_errs:
        evidence_ok = False
        errors.extend(traj_errs)
        modes.extend(traj_modes)

    # 5. Math verification against deduped SQLite snapshots
    candidates = build_candidates_from_bundle(bundle, trace_constraints, allow_missing_outcome_value=True)
    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}
    has_req_outcome_val = bool(req.get("outcome_value_usd"))
    has_custom_contrib = bool(trace_constraints and trace_constraints.per_ad_contributions)

    for dm in plan.decision_metrics_json:
        key = (dm.ad_variant_id, dm.scope.scope_id)
        if key not in cand_map:
            continue
        ref_cand = cand_map[key]

        if dm.spend_usd is not None and abs(float(dm.spend_usd) - float(ref_cand.spend_usd)) > 0.05:
            math_ok = False
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) spend_usd: got {dm.spend_usd}, expected {ref_cand.spend_usd}."
            )
            modes.append(FailureMode.math_drift)
        if (
            dm.qualifying_outcomes is not None
            and ref_cand.qualifying_outcomes is not None
            and dm.qualifying_outcomes != ref_cand.qualifying_outcomes
        ):
            math_ok = False
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) qualifying_outcomes: got {dm.qualifying_outcomes}, expected {ref_cand.qualifying_outcomes}."
            )
            modes.append(FailureMode.math_drift)

        # Check secondary status, rate, and meets_limit
        if dm.secondary.status != ref_cand.secondary_status:
            math_ok = False
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) secondary status: got {dm.secondary.status.value}, expected {ref_cand.secondary_status.value}."
            )
            modes.append(FailureMode.math_drift)
        elif ref_cand.secondary_status == MetricStatus.confirmed and ref_cand.secondary_value is not None:
            if dm.secondary.value is None or abs(float(dm.secondary.value) - float(ref_cand.secondary_value)) > 0.05:
                math_ok = False
                errors.append(
                    f"Math drift on ({key[0]}, {key[1]}) secondary value: got {dm.secondary.value}, expected {ref_cand.secondary_value}."
                )
                modes.append(FailureMode.math_drift)
            if dm.secondary.meets_limit != ref_cand.meets_secondary_limit:
                math_ok = False
                errors.append(
                    f"Guardrail drift on ({key[0]}, {key[1]}) meets_limit: got {dm.secondary.meets_limit}, expected {ref_cand.meets_secondary_limit}."
                )
                modes.append(FailureMode.math_drift)

        # Check primary status & value (skip net_value exact comparison when unit value is stated only in question text)
        if dm.primary.status != ref_cand.primary_status:
            math_ok = False
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) primary status: got {dm.primary.status.value}, expected {ref_cand.primary_status.value}."
            )
            modes.append(FailureMode.math_drift)
        elif ref_cand.primary_status == MetricStatus.confirmed and ref_cand.primary_value is not None:
            if req["objective"] != "net_value" or has_req_outcome_val or has_custom_contrib:
                if dm.primary.value is None or abs(float(dm.primary.value) - float(ref_cand.primary_value)) > 0.05:
                    math_ok = False
                    errors.append(
                        f"Math drift on ({key[0]}, {key[1]}) primary value: got {dm.primary.value}, expected {ref_cand.primary_value}."
                    )
                    modes.append(FailureMode.math_drift)

    dedup_modes = list(dict.fromkeys(modes))
    passed = decision_ok and evidence_ok and math_ok
    unallocated_all = budget > 0 and abs(float(plan.unallocated_budget_usd) - budget) < 0.01
    all_warnings = list(dict.fromkeys([*warnings, *agentltl_warnings, *unresolved_opt_warnings]))
    return Tier1CaseResult(
        case_id=plan.case_id,
        passed=passed,
        decision_passed=decision_ok,
        evidence_passed=evidence_ok,
        math_passed=math_ok,
        repair_rounds=repair_rounds,
        model_retries=model_retries,
        escalated=escalated,
        unallocated_all=unallocated_all,
        tools_called=tools_called,
        failure_modes=dedup_modes,
        errors=errors,
        warnings=all_warnings,
        agentltl_warnings=agentltl_warnings,
        unresolved_opt_verifier_warnings=unresolved_opt_warnings,
    )


def compare_to_ground_truth(pred: CampaignPlanRow, gt: CampaignPlanRow) -> GroundTruthDiff:
    """Compare a predicted CampaignPlanRow against a ground-truth worked row (e.g. sample_output.csv)."""
    pred_allocs = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in pred.allocations_json}
    gt_allocs = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in gt.allocations_json}

    all_keys = set(pred_allocs) | set(gt_allocs)
    l1_delta = float(sum(abs(pred_allocs.get(k, 0) - gt_allocs.get(k, 0)) for k in all_keys))
    exact_alloc = pred_allocs == gt_allocs
    unalloc_match = abs(float(pred.unallocated_budget_usd) - float(gt.unallocated_budget_usd)) < 0.01

    pred_dm = {(d.ad_variant_id, d.scope.scope_id): d.secondary.meets_limit for d in pred.decision_metrics_json}
    gt_dm = {(d.ad_variant_id, d.scope.scope_id): d.secondary.meets_limit for d in gt.decision_metrics_json}
    shared_keys = set(pred_dm) & set(gt_dm)
    guardrail_ok = all(pred_dm[k] == gt_dm[k] for k in shared_keys) and (len(gt_dm) == 0 or len(shared_keys) > 0)

    creative_match = bool(pred.creative_recommendations_json) == bool(gt.creative_recommendations_json)
    pred_comp_statuses = sorted(c.status for c in pred.comparisons_json)
    gt_comp_statuses = sorted(c.status for c in gt.comparisons_json)
    comp_match = pred_comp_statuses == gt_comp_statuses

    return GroundTruthDiff(
        case_id=pred.case_id,
        exact_allocation_match=exact_alloc,
        l1_budget_delta_usd=l1_delta,
        unallocated_match=unalloc_match,
        guardrail_agreement=guardrail_ok,
        creative_presence_match=creative_match,
        comparison_status_match=comp_match,
    )
