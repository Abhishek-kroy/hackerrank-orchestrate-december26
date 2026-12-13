"""Deterministic constrained budget allocator (greedy + scipy.optimize.milp) and Tier 1 verifier."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp

from math_engine.metrics import compute_primary_metric, compute_secondary_metric
from schemas.contracts import (
    AllocationItem,
    CampaignPlanRow,
    ExtractedCaseConstraints,
    MetricStatus,
    PrimaryMetric,
    ScopeRef,
)


class AllocationCandidate(BaseModel):
    """One candidate (ad_variant_id, scope_id) evaluated at as_of."""

    ad_variant_id: str
    scope_id: str
    spend_usd: float
    qualifying_outcomes: int | None
    primary_value: float | int | None
    primary_status: MetricStatus
    secondary_value: float | None
    secondary_status: MetricStatus
    meets_secondary_limit: bool | None
    eligible: bool
    scope_cap_usd: float | None = None
    ad_cap_usd: float | None = None
    effective_cap_usd: int = 0
    efficiency_per_dollar: float = 0.0
    primary_name: str = ""
    primary_unit: str = "USD"
    secondary_name: str = ""
    secondary_operator: str = "<="
    secondary_limit: float = 0.0
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    is_discrete_block: bool = False
    block_price_usd: int | None = None
    projected_outcomes: int | None = None
    projected_net_value: float | None = None


def build_candidates_from_bundle(
    bundle: dict[str, Any],
    constraints: ExtractedCaseConstraints | None = None,
    *,
    allow_missing_outcome_value: bool = False,
) -> list[AllocationCandidate]:
    """Convert a cutoff-filtered case bundle into normalized AllocationCandidates."""
    req = bundle["request"]
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])
    budget = float(req["budget_usd"])
    outcome_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

    scope_by_id = {s["scope_id"]: s for s in bundle["eligible_scopes"] + bundle["ineligible_scopes"]}
    limit_by_key = {(l["scope_id"], l["ad_id"]): l for l in bundle["active_ad_limits"]}

    blocked_pairs: set[tuple[str | None, str | None]] = set()
    block_map: dict[tuple[str, str], Any] = {}
    override_caps: dict[tuple[str | None, str | None], float] = {}
    per_ad_contrib: dict[str, float] = {}

    if constraints:
        for st in constraints.eligibility_stops:
            if st.blocked:
                blocked_pairs.add((st.ad_id, st.scope_id))
        for db in constraints.discrete_blocks:
            block_map[(db.ad_id, db.scope_id)] = db
        for sc in constraints.spend_caps:
            override_caps[(sc.ad_id, sc.scope_id)] = sc.max_spend_usd
        per_ad_contrib = constraints.per_ad_contribution_map()

    # Aggregate deliveries per (ad_id, scope_id) if multiple deliveries exist in same scope/ad
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in bundle["deliveries"]:
        grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    candidates: list[AllocationCandidate] = []
    for (ad_id, scope_id), delivs in sorted(grouped.items()):
        scope = scope_by_id.get(scope_id, {})
        eligible = scope.get("eligible") == 1
        if (ad_id, scope_id) in blocked_pairs or (ad_id, None) in blocked_pairs or (None, scope_id) in blocked_pairs:
            eligible = False

        total_spend = sum(float(d["spend_usd"]) for d in delivs)
        total_out = 0
        out_pending = False
        out_unavail = False
        total_num = 0
        total_den = 0
        sec_pending = False
        sec_unavail = False

        for d in delivs:
            outs = [o for o in d["outcomes"] if o["event"] == success_event] or d["outcomes"]
            if not outs:
                out_unavail = True
            else:
                o = outs[0]
                if o["status"] == "confirmed" and o["count"] is not None:
                    total_out += int(o["count"])
                elif o["status"] == "pending":
                    out_pending = True
                else:
                    out_unavail = True

            secs = [s for s in d["secondary_reports"] if s["metric"] == sec_metric] or d["secondary_reports"]
            if not secs:
                sec_unavail = True
            else:
                s = secs[0]
                if s["status"] == "confirmed" and s["numerator"] is not None and s["denominator"]:
                    total_num += int(s["numerator"])
                    total_den += int(s["denominator"])
                elif s["status"] == "pending":
                    sec_pending = True
                else:
                    sec_unavail = True

        p_status = MetricStatus.pending if out_pending else (MetricStatus.unavailable if out_unavail else MetricStatus.confirmed)
        s_status = MetricStatus.pending if sec_pending else (MetricStatus.unavailable if sec_unavail or total_den == 0 else MetricStatus.confirmed)

        blk = block_map.get((ad_id, scope_id))
        eff_ov = per_ad_contrib.get(ad_id, outcome_val)
        if eff_ov is None and blk is not None and blk.per_unit_contribution_usd is not None:
            eff_ov = blk.per_unit_contribution_usd
        eff_inc = blk.incentive_cost_usd if (blk is not None and blk.incentive_cost_usd) else inc_cost

        has_any_custom_contrib = bool(per_ad_contrib) or any(
            b.per_unit_contribution_usd is not None for b in block_map.values()
        )
        if objective == "net_value" and eff_ov is None and (allow_missing_outcome_value or has_any_custom_contrib):
            primary = PrimaryMetric(
                name="net_value",
                value=None,
                unit="USD",
                status=MetricStatus.unavailable,
            )
            eligible = False
        else:
            primary = compute_primary_metric(
                objective=objective,
                spend_usd=total_spend,
                qualifying_outcomes=total_out if p_status == MetricStatus.confirmed else None,
                status=p_status,
                outcome_value_usd=eff_ov,
                incentive_cost_usd=eff_inc,
            )
        secondary = compute_secondary_metric(
            name=sec_metric,
            numerator=total_num if s_status == MetricStatus.confirmed else None,
            denominator=total_den if s_status == MetricStatus.confirmed else None,
            operator=sec_op,
            limit_pct=sec_limit,
            status=s_status,
        )

        scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else None
        lim_row = limit_by_key.get((scope_id, ad_id))
        ad_cap = float(lim_row["max_spend_usd"]) if lim_row and lim_row.get("max_spend_usd") is not None else None
        for key in ((ad_id, scope_id), (ad_id, None), (None, scope_id)):
            if key in override_caps:
                cap_v = float(override_caps[key])
                ad_cap = cap_v if ad_cap is None else min(ad_cap, cap_v)

        cap_candidates = [budget]
        if scope_cap is not None:
            cap_candidates.append(scope_cap)
        if ad_cap is not None:
            cap_candidates.append(ad_cap)
        eff_cap = max(0, int(math.floor(min(cap_candidates))))

        # Efficiency per $1 of spend for linear allocation ranking
        eff_per_dollar = 0.0
        if total_spend > 0 and primary.status == MetricStatus.confirmed and primary.value is not None:
            if objective == "net_value" and eff_ov is not None:
                eff_per_dollar = ((total_out * (eff_ov - eff_inc)) - total_spend) / total_spend
            else:
                eff_per_dollar = total_out / total_spend

        candidates.append(
            AllocationCandidate(
                ad_variant_id=ad_id,
                scope_id=scope_id,
                spend_usd=round(total_spend, 2),
                qualifying_outcomes=total_out if p_status == MetricStatus.confirmed else None,
                primary_value=primary.value,
                primary_status=primary.status,
                secondary_value=float(secondary.value) if secondary.value is not None else None,
                secondary_status=secondary.status,
                meets_secondary_limit=secondary.meets_limit,
                eligible=eligible,
                scope_cap_usd=scope_cap,
                ad_cap_usd=ad_cap,
                effective_cap_usd=eff_cap,
                efficiency_per_dollar=eff_per_dollar,
                primary_name=primary.name,
                primary_unit=primary.unit,
                secondary_name=secondary.name,
                secondary_operator=secondary.operator,
                secondary_limit=float(secondary.limit),
                secondary_numerator=total_num if s_status == MetricStatus.confirmed else None,
                secondary_denominator=total_den if total_den > 0 else None,
                is_discrete_block=bool(blk),
                block_price_usd=blk.block_price_usd if blk else None,
            )
        )
    return candidates


def build_decision_metric_defaults(candidates: list[AllocationCandidate]) -> list[dict[str, Any]]:
    """Build exact DecisionMetricItem-compatible dicts directly from AllocationCandidates."""
    items: list[dict[str, Any]] = []
    for c in candidates:
        items.append(
            {
                "ad_variant_id": c.ad_variant_id,
                "scope": {"scope_id": c.scope_id},
                "spend_usd": c.spend_usd,
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": {
                    "name": c.primary_name,
                    "value": c.primary_value,
                    "unit": c.primary_unit,
                    "status": c.primary_status.value,
                },
                "secondary": {
                    "name": c.secondary_name,
                    "value": c.secondary_value,
                    "unit": "percent",
                    "status": c.secondary_status.value,
                    "operator": c.secondary_operator,
                    "limit": c.secondary_limit,
                    "meets_limit": c.meets_secondary_limit,
                    "numerator": c.secondary_numerator,
                    "denominator": c.secondary_denominator,
                },
            }
        )
    return items


def filter_eligible_candidates(
    candidates: list[AllocationCandidate],
    constraints: ExtractedCaseConstraints | None = None,
) -> list[AllocationCandidate]:
    """Keep only candidates eligible on scope, secondary guardrail, confirmed outcomes, and min threshold."""
    min_out = constraints.min_confirmed_outcomes if constraints else None
    out: list[AllocationCandidate] = []
    for c in candidates:
        if not c.eligible:
            continue
        if c.primary_status != MetricStatus.confirmed or c.qualifying_outcomes is None:
            continue
        if c.secondary_status != MetricStatus.confirmed or c.meets_secondary_limit is not True:
            continue
        if c.effective_cap_usd <= 0 and not c.is_discrete_block:
            continue
        if min_out is not None and c.qualifying_outcomes < min_out:
            continue
        out.append(c)
    return out


def allocate_budget(
    *,
    budget_usd: float,
    candidates: list[AllocationCandidate],
    objective: str,
    constraints: ExtractedCaseConstraints | None = None,
) -> tuple[list[AllocationItem], int | float]:
    """Deterministically allocate budget using greedy/MILP under scope, ad, and shared caps."""
    valid = filter_eligible_candidates(candidates, constraints)
    if not valid or budget_usd <= 0:
        unalloc = int(budget_usd) if float(budget_usd).is_integer() else round(float(budget_usd), 2)
        return [], unalloc

    # Mode A: Discrete indivisible blocks
    discrete = [c for c in valid if c.is_discrete_block and c.block_price_usd is not None]
    if discrete:
        feasible_blocks = [
            c for c in discrete
            if c.block_price_usd is not None
            and c.block_price_usd <= budget_usd
            and (c.scope_cap_usd is None or c.block_price_usd <= c.scope_cap_usd)
            and (c.ad_cap_usd is None or c.block_price_usd <= c.ad_cap_usd)
            and (objective != "net_value" or (c.projected_net_value is not None and c.projected_net_value > 0))
        ]
        if not feasible_blocks:
            unalloc = int(budget_usd) if float(budget_usd).is_integer() else round(float(budget_usd), 2)
            return [], unalloc

        n = len(feasible_blocks)
        scores = np.array(
            [
                -(c.projected_net_value if objective == "net_value" and c.projected_net_value is not None
                  else float(c.projected_outcomes if c.projected_outcomes is not None else c.efficiency_per_dollar * (c.block_price_usd or 0)))
                for c in feasible_blocks
            ],
            dtype=float,
        )
        A = np.array([[float(c.block_price_usd or 0) for c in feasible_blocks]], dtype=float)
        res = milp(
            c=scores,
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, -np.inf, float(budget_usd)),
        )
        chosen: list[AllocationItem] = []
        if res.success:
            for idx, val in enumerate(res.x):
                if val > 0.5:
                    blk = feasible_blocks[idx]
                    chosen.append(
                        AllocationItem(
                            ad_variant_id=blk.ad_variant_id,
                            scope=ScopeRef(scope_id=blk.scope_id),
                            allocation_usd=int(blk.block_price_usd or 0),
                        )
                    )
        spent = sum(a.allocation_usd for a in chosen)
        rem = round(float(budget_usd) - spent, 2)
        return chosen, int(rem) if rem.is_integer() else rem

    # Mode B: Integer-USD MILP honoring total budget, scope caps, ad caps, and shared caps
    n = len(valid)
    int_budget = int(math.floor(budget_usd))
    # Tiny deterministic tie-breaker by candidate order so equal-efficiency scopes stay stable
    c_obj = np.array(
        [-(c.efficiency_per_dollar + 1e-9 * (n - i)) for i, c in enumerate(valid)],
        dtype=float,
    )
    ub = np.array([float(c.effective_cap_usd) for c in valid], dtype=float)
    rows: list[list[float]] = []
    ubs: list[float] = []

    # 1. Total budget
    rows.append([1.0] * n)
    ubs.append(float(int_budget))

    # 2. Scope caps (prevent multiple ads in same scope from exceeding scope.max_spend_usd)
    scope_caps: dict[str, float] = {}
    for c in valid:
        if c.scope_cap_usd is not None:
            scope_caps[c.scope_id] = c.scope_cap_usd
    for sid, scap in sorted(scope_caps.items()):
        row = [1.0 if c.scope_id == sid else 0.0 for c in valid]
        if sum(row) > 0:
            rows.append(row)
            ubs.append(float(math.floor(scap)))

    # 3. Shared multi-ad / multi-scope caps
    if constraints:
        for sc in constraints.shared_caps:
            row = []
            for c in valid:
                ad_ok = (not sc.ad_ids) or (c.ad_variant_id in sc.ad_ids)
                sc_ok = (not sc.scope_ids) or (c.scope_id in sc.scope_ids)
                row.append(1.0 if (ad_ok and sc_ok) else 0.0)
            if sum(row) > 0:
                rows.append(row)
                ubs.append(float(math.floor(sc.max_shared_spend_usd)))

    A = np.array(rows, dtype=float)
    res = milp(
        c=c_obj,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), ub),
        constraints=LinearConstraint(A, -np.inf, np.array(ubs, dtype=float)),
    )

    allocs: list[AllocationItem] = []
    if res.success:
        # Order output by descending efficiency
        indexed = sorted(
            [(idx, int(round(val))) for idx, val in enumerate(res.x) if round(val) > 0],
            key=lambda x: -valid[x[0]].efficiency_per_dollar,
        )
        for idx, amt in indexed:
            cand = valid[idx]
            allocs.append(
                AllocationItem(
                    ad_variant_id=cand.ad_variant_id,
                    scope=ScopeRef(scope_id=cand.scope_id),
                    allocation_usd=amt,
                )
            )
    spent = sum(a.allocation_usd for a in allocs)
    rem = round(float(budget_usd) - spent, 2)
    return allocs, int(rem) if rem.is_integer() else rem


def verify_plan_tier1(
    plan: CampaignPlanRow,
    bundle: dict[str, Any],
    constraints: ExtractedCaseConstraints | None = None,
) -> list[str]:
    """Deterministic Tier 1 verifier: checks budget, eligibility, caps, guardrails, and citations."""
    errors: list[str] = []
    req = bundle["request"]
    budget = float(req["budget_usd"])

    # 1. Budget reconciliation
    try:
        plan.validate_budget_reconciliation(budget)
    except ValueError as e:
        errors.append(str(e))

    eligible_scope_map = {s["scope_id"]: s for s in bundle["eligible_scopes"]}
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in bundle["active_ad_limits"]}
    dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}

    scope_totals: dict[str, int] = {}
    for alloc in plan.allocations_json:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        amt = alloc.allocation_usd

        # 2. Scope eligibility
        if sid not in eligible_scope_map:
            errors.append(f"Allocation ({aid}, {sid}) uses ineligible or unknown scope")
            continue

        scope_totals[sid] = scope_totals.get(sid, 0) + amt

        # 3. Active ad limit
        lim = active_limit_map.get((sid, aid))
        if lim is not None and lim.get("max_spend_usd") is not None:
            if amt > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(f"Allocation ({aid}, {sid})=${amt} exceeds active ad_limit ${lim['max_spend_usd']}")

        # 4. Decision metrics guardrail check
        dm = dm_map.get((aid, sid))
        if dm is not None:
            if dm.secondary.status != MetricStatus.confirmed or dm.secondary.meets_limit is not True:
                errors.append(
                    f"Allocation ({aid}, {sid}) does not have confirmed passing secondary metric "
                    f"(status={dm.secondary.status.value}, meets_limit={dm.secondary.meets_limit})"
                )

    # 5. Scope caps
    for sid, tot in scope_totals.items():
        scap = eligible_scope_map[sid].get("max_spend_usd")
        if scap is not None and tot > float(scap) + 1e-6:
            errors.append(f"Scope {sid} total spend ${tot} exceeds scope cap ${scap}")

    # 6. Shared caps from constraints
    if constraints:
        for sc in constraints.shared_caps:
            tot = sum(
                a.allocation_usd
                for a in plan.allocations_json
                if ((not sc.ad_ids) or a.ad_variant_id in sc.ad_ids)
                and ((not sc.scope_ids) or a.scope.scope_id in sc.scope_ids)
            )
            if tot > sc.max_shared_spend_usd + 1e-6:
                errors.append(f"Shared cap {sc.ad_ids} total ${tot} exceeds ${sc.max_shared_spend_usd}")

    # 7. Citation existence against cutoff-filtered bundle
    known_ids: set[str] = {bundle["case_id"]}
    for s in bundle["eligible_scopes"] + bundle["ineligible_scopes"]:
        known_ids.add(s["scope_id"])
    for aid in bundle["ads"]:
        known_ids.add(aid)
    for l in bundle["active_ad_limits"] + bundle["scheduled_future_limits"]:
        known_ids.add(l["limit_id"])
    for d in bundle["deliveries"]:
        known_ids.add(d["delivery_id"])
        for o in d["outcomes"] + d["funnels"]:
            known_ids.add(o["report_id"])
        for sr in d["secondary_reports"]:
            known_ids.add(sr["report_id"])
        for vs in d["video_segments"]:
            known_ids.add(vs["segment_report_id"])
    for cid in bundle["ab_tests"]:
        known_ids.add(cid)
    for pd in bundle["peer_evidence"]:
        known_ids.add(pd["delivery_id"])
        known_ids.add(pd["ad_id"])
        known_ids.add(pd["scope_id"])
        for o in pd["outcomes"] + pd["funnels"]:
            known_ids.add(o["report_id"])
        for sr in pd["secondary_reports"]:
            known_ids.add(sr["report_id"])

    for ref in plan.evidence_refs_json:
        if ref.source_id not in known_ids:
            errors.append(f"Citation '{ref.source_id}' not found in cutoff-filtered bundle")

    for cr in plan.creative_recommendations_json:
        if cr.source_id and cr.source_id not in known_ids:
            errors.append(
                f"creative_recommendations_json source_id '{cr.source_id}' is not a valid bundle ID "
                "(use real ad_, delivery_, ab-test_, or video-segment_ ID, never synthetic keys)"
            )

    # 8. Deterministic decision_metrics_json math & spend verification against bundle candidates
    candidates = build_candidates_from_bundle(bundle, constraints, allow_missing_outcome_value=True)
    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}
    if constraints and constraints.min_confirmed_outcomes is not None:
        for a in plan.allocations_json:
            ref_a = cand_map.get((a.ad_variant_id, a.scope.scope_id))
            if ref_a and (ref_a.qualifying_outcomes is None or ref_a.qualifying_outcomes < constraints.min_confirmed_outcomes):
                errors.append(
                    f"Allocation ({a.ad_variant_id}, {a.scope.scope_id}) has {ref_a.qualifying_outcomes} confirmed outcomes "
                    f"< required min_confirmed_outcomes={constraints.min_confirmed_outcomes}"
                )
    has_req_outcome_val = bool(req.get("outcome_value_usd"))
    has_custom_contrib = bool(
        constraints
        and (
            constraints.per_ad_contributions
            or any(b.per_unit_contribution_usd is not None for b in constraints.discrete_blocks)
        )
    )

    for dm in plan.decision_metrics_json:
        key = (dm.ad_variant_id, dm.scope.scope_id)
        if key not in cand_map:
            continue
        ref_cand = cand_map[key]

        if dm.spend_usd is not None and abs(float(dm.spend_usd) - float(ref_cand.spend_usd)) > 0.05:
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) spend_usd: got {dm.spend_usd}, expected historical spend {ref_cand.spend_usd} (do not overwrite with new allocation)"
            )
        if (
            dm.qualifying_outcomes is not None
            and ref_cand.qualifying_outcomes is not None
            and dm.qualifying_outcomes != ref_cand.qualifying_outcomes
        ):
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) qualifying_outcomes: got {dm.qualifying_outcomes}, expected {ref_cand.qualifying_outcomes}"
            )
        if dm.secondary.status != ref_cand.secondary_status:
            errors.append(
                f"Math drift on ({key[0]}, {key[1]}) secondary status: got {dm.secondary.status.value}, expected {ref_cand.secondary_status.value}"
            )
        elif ref_cand.secondary_status == MetricStatus.confirmed and ref_cand.secondary_value is not None:
            if dm.secondary.value is None or abs(float(dm.secondary.value) - float(ref_cand.secondary_value)) > 0.05:
                errors.append(
                    f"Math drift on ({key[0]}, {key[1]}) secondary value: got {dm.secondary.value}, expected {ref_cand.secondary_value}"
                )
            if dm.secondary.meets_limit != ref_cand.meets_secondary_limit:
                errors.append(
                    f"Guardrail drift on ({key[0]}, {key[1]}) meets_limit: got {dm.secondary.meets_limit}, expected {ref_cand.meets_secondary_limit}"
                )
        if req["objective"] != "net_value" or has_req_outcome_val or has_custom_contrib:
            if dm.primary.status != ref_cand.primary_status:
                errors.append(
                    f"Math drift on ({key[0]}, {key[1]}) primary status: got {dm.primary.status.value}, expected {ref_cand.primary_status.value}"
                )
            elif ref_cand.primary_status == MetricStatus.confirmed and ref_cand.primary_value is not None:
                if dm.primary.value is None or abs(float(dm.primary.value) - float(ref_cand.primary_value)) > 0.05:
                    errors.append(
                        f"Math drift on ({key[0]}, {key[1]}) primary value: got {dm.primary.value}, expected {ref_cand.primary_value}"
                    )

    return errors
