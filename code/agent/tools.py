"""Typed PydanticAI tools with flat Gemini/Groq-safe parameter schemas."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from pydantic_ai import RunContext

from config import DATASET_DIR, UsageTracker
from data.db import get_peer_evidence
from math_engine.allocator import (
    allocate_budget,
    build_candidates_from_bundle,
    build_decision_metric_defaults,
    verify_plan_tier1,
)
from math_engine.metrics import (
    compute_test_feasibility,
    max_tolerable_events,
    pool_deliveries,
    project_discrete_block,
    stress_test_cohort,
)
from media.indexer import MediaInspectorBackend, build_text_only_entry
from media.schemas import CreativeIndexEntry
from media.tools import inspect_media_detail
from schemas.contracts import CampaignPlanRow, ExtractedCaseConstraints, TestTermsSpec


@dataclass
class AgentDeps:
    """Per-case dependencies and trace capture passed via RunContext."""

    case_id: str
    bundle: dict[str, Any]
    creative_cache: dict[str, CreativeIndexEntry] = field(default_factory=dict)
    constraints: ExtractedCaseConstraints | None = None
    media_backend: MediaInspectorBackend | None = None
    tracker: UsageTracker | None = None
    dataset_dir: Path = DATASET_DIR
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    last_simulation_errors: list[str] = field(default_factory=list)

    def log_tool(self, tool_name: str, args: dict[str, Any], result: Any) -> None:
        self.tool_trace.append({"tool": tool_name, "args": args, "result": result})


def run_allocator_tool(
    ctx: RunContext[AgentDeps],
    constraints_json: str | None = None,
) -> dict[str, Any]:
    """Run deterministic greedy/MILP budget allocator.

    Pass null for constraints_json unless any of these ExtractedCaseConstraints fields apply:
    - shared_caps: [{"ad_ids": [...], "scope_ids": [...], "max_shared_spend_usd": ...}] (>=2 entities)
    - discrete_blocks: [{"ad_id": ..., "scope_id": ..., "block_price_usd": ..., "per_unit_contribution_usd": ...}]
    - min_confirmed_outcomes: integer minimum confirmed qualifying outcomes (e.g. "require at least 9 confirmed outcomes")
    - per_ad_contributions: {"ad_XX": 18.0} when net_value per-unit contribution is stated in question/ad_limits.reason
    - eligibility_stops: [{"ad_id": ..., "scope_id": ..., "blocked": true, "reason": ...}]
    """
    eff_constraints = ctx.deps.constraints
    if constraints_json is not None and constraints_json.strip():
        try:
            eff_constraints = ExtractedCaseConstraints.model_validate_json(constraints_json)
            if not eff_constraints.case_id:
                eff_constraints.case_id = ctx.deps.case_id
            ctx.deps.constraints = eff_constraints
        except ValidationError as exc:
            err = {
                "valid": False,
                "error": (
                    f"Invalid constraints_json: {exc}. Do NOT pass raw eligible_scopes/budget_usd; "
                    "pass null unless ExtractedCaseConstraints fields (shared_caps, discrete_blocks, "
                    "min_confirmed_outcomes, per_ad_contributions, eligibility_stops) are needed."
                ),
            }
            ctx.deps.log_tool("run_allocator_tool", {"constraints_json": constraints_json}, err)
            return err

    bundle = ctx.deps.bundle
    req = bundle["request"]
    try:
        candidates = build_candidates_from_bundle(bundle, eff_constraints)
    except ValueError as exc:
        if "outcome_value_usd" in str(exc):
            err = {
                "valid": False,
                "error": (
                    f"{exc}. Extract each ad's per-unit contribution (and incentive_cost_usd if stated) "
                    "from `ad_limits.reason` or `question` (e.g., 'Contribution is $N per qualifying order') "
                    "and pass `constraints_json='{\"per_ad_contributions\": {\"ad_XX\": 18.0}}'` "
                    "(or set `per_unit_contribution_usd` in `discrete_blocks`)."
                ),
            }
            ctx.deps.log_tool("run_allocator_tool", {"constraints_json": constraints_json}, err)
            return err
        raise

    # Populate discrete block projections if discrete_blocks are defined in constraints
    if eff_constraints and eff_constraints.discrete_blocks:
        inc_cost = float(req.get("incentive_cost_usd") or 0.0)
        blk_map = {(b.ad_id, b.scope_id): b for b in eff_constraints.discrete_blocks}
        for c in candidates:
            blk = blk_map.get((c.ad_variant_id, c.scope_id))
            if blk and c.spend_usd > 0 and c.qualifying_outcomes is not None:
                contrib = blk.per_unit_contribution_usd
                if contrib is None:
                    contrib = eff_constraints.per_ad_contribution_map().get(c.ad_variant_id)
                if contrib is None and req.get("outcome_value_usd"):
                    contrib = float(req["outcome_value_usd"])
                proj = project_discrete_block(
                    block_price_usd=blk.block_price_usd,
                    historical_spend_usd=c.spend_usd,
                    historical_outcomes=c.qualifying_outcomes,
                    per_unit_contribution_usd=contrib,
                    incentive_cost_usd=blk.incentive_cost_usd or inc_cost,
                )
                c.projected_outcomes = proj["projected_outcomes"]
                c.projected_net_value = proj.get("net_value_usd")

    allocs, unalloc = allocate_budget(
        budget_usd=float(req["budget_usd"]),
        candidates=candidates,
        objective=req["objective"],
        constraints=eff_constraints,
    )
    out = {
        "allocations": [a.model_dump(mode="json") for a in allocs],
        "unallocated_budget_usd": unalloc,
        "decision_metrics_defaults": build_decision_metric_defaults(candidates),
        "candidates": [c.model_dump(mode="json") for c in candidates],
    }
    ctx.deps.log_tool(
        "run_allocator_tool",
        {"constraints": eff_constraints.model_dump(mode="json") if eff_constraints else None},
        out,
    )
    return out


def run_cohort_and_test_math_tool(
    ctx: RunContext[AgentDeps],
    operation: Literal["stress_test", "max_tolerable", "pool_deliveries", "project_block", "test_feasibility"],
    numerator: int | None = None,
    denominator: int | None = None,
    delta_numerator: int = 0,
    operator: Literal["<=", ">="] = "<=",
    limit_pct: float = 0.0,
    delivery_ids: list[str] | None = None,
    eligible_only: bool = True,
    block_price_usd: float | None = None,
    historical_spend_usd: float | None = None,
    historical_outcomes: int | None = None,
    per_unit_contribution_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
    test_terms_json: str | None = None,
    available_budget_usd: float | None = None,
) -> dict[str, Any]:
    """Run exact deterministic math for cohort stress tests, pooling, discrete blocks, or test feasibility."""
    req = ctx.deps.bundle["request"]
    res: dict[str, Any]
    if operation == "stress_test":
        if numerator is None or denominator is None:
            return {"error": "stress_test requires numerator and denominator"}
        res = stress_test_cohort(
            numerator=numerator,
            denominator=denominator,
            delta_numerator=delta_numerator,
            operator=operator,
            limit_pct=limit_pct,
        )
    elif operation == "max_tolerable":
        if denominator is None:
            return {"error": "max_tolerable requires denominator"}
        res = {
            "max_tolerable_events": max_tolerable_events(
                denominator=denominator,
                operator=operator,
                limit_pct=limit_pct,
            )
        }
    elif operation == "pool_deliveries":
        want_ids = set(delivery_ids or [])
        delivs = [
            d for d in ctx.deps.bundle["deliveries"]
            if (not want_ids or d["delivery_id"] in want_ids)
        ]
        ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        inc = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None
        pooled = pool_deliveries(
            delivs,
            objective=req["objective"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=float(req["secondary_limit_pct"]),
            outcome_value_usd=ov,
            incentive_cost_usd=inc,
            eligible_only=eligible_only,
        )
        res = {
            "delivery_ids": pooled["delivery_ids"],
            "spend_usd": pooled["spend_usd"],
            "qualifying_outcomes": pooled["qualifying_outcomes"],
            "primary": pooled["primary"].model_dump(mode="json"),
            "secondary": pooled["secondary"].model_dump(mode="json"),
        }
    elif operation == "project_block":
        if block_price_usd is None or historical_spend_usd is None or historical_outcomes is None:
            return {"error": "project_block requires block_price_usd, historical_spend_usd, historical_outcomes"}
        res = project_discrete_block(
            block_price_usd=block_price_usd,
            historical_spend_usd=historical_spend_usd,
            historical_outcomes=historical_outcomes,
            per_unit_contribution_usd=per_unit_contribution_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
    elif operation == "test_feasibility":
        if not test_terms_json or available_budget_usd is None:
            return {"error": "test_feasibility requires test_terms_json and available_budget_usd"}
        try:
            terms = TestTermsSpec.model_validate_json(test_terms_json)
        except ValidationError as exc:
            return {"error": f"Invalid test_terms_json: {exc}"}
        res = compute_test_feasibility(terms, available_budget_usd=available_budget_usd)
    else:
        return {"error": f"Unknown operation '{operation}'"}

    ctx.deps.log_tool("run_cohort_and_test_math_tool", {"operation": operation}, res)
    return res


def get_creative_index_tool(ctx: RunContext[AgentDeps], ad_id: str) -> dict[str, Any]:
    """Zero-cost lookup for an ad's cached creative summary, copy, and segment breakdown."""
    if ad_id in ctx.deps.creative_cache:
        res = ctx.deps.creative_cache[ad_id].model_dump(mode="json")
    elif ad_id in ctx.deps.bundle["ads"] and not ctx.deps.bundle["ads"][ad_id]["media_paths"]:
        res = build_text_only_entry(ctx.deps.bundle["ads"][ad_id]).model_dump(mode="json")
    else:
        res = {"ad_id": ad_id, "status": "not_in_cache", "hint": "Call inspect_media_detail_tool if visual details are needed."}
    ctx.deps.log_tool("get_creative_index_tool", {"ad_id": ad_id}, res)
    return res


def inspect_media_detail_tool(ctx: RunContext[AgentDeps], ad_id: str, question: str) -> dict[str, Any]:
    """Live multimodal VLM inspection of an ad's image, carousel, or video for visual/timestamp questions."""
    res = inspect_media_detail(
        ad_id,
        question,
        dataset_dir=ctx.deps.dataset_dir,
        backend=ctx.deps.media_backend,
        tracker=ctx.deps.tracker,
    )
    ctx.deps.log_tool("inspect_media_detail_tool", {"ad_id": ad_id, "question": question}, res)
    return res


def get_peer_evidence_tool(
    ctx: RunContext[AgentDeps],
    delivery_ids: list[str] | None = None,
    brand: str | None = None,
) -> list[dict[str, Any]]:
    """Lookup peer benchmark deliveries (ad_source='peer', case_id IS NULL) strictly up to as_of."""
    req = ctx.deps.bundle["request"]
    res = get_peer_evidence(
        campaign_id=req["campaign_id"] if not delivery_ids and not brand else None,
        delivery_ids=delivery_ids,
        brand=brand,
        as_of=req["as_of"],
        dataset_dir=ctx.deps.dataset_dir,
    )
    ctx.deps.log_tool("get_peer_evidence_tool", {"delivery_ids": delivery_ids, "brand": brand}, res)
    return res


def simulate_allocation_and_test(
    ctx: RunContext[AgentDeps],
    draft_plan_json: str,
    constraints_json: str | None = None,
) -> dict[str, Any]:
    """Validate draft CampaignPlanRow JSON string against Pydantic schema and Tier 1 cutoff/cap/guardrail/citation rules."""
    try:
        draft_plan = CampaignPlanRow.model_validate_json(draft_plan_json)
    except ValidationError as exc:
        errs = [f"Schema validation error: {exc}"]
        ctx.deps.last_simulation_errors = errs
        res = {"valid": False, "errors": errs}
        ctx.deps.log_tool("simulate_allocation_and_test", {"case_id": ctx.deps.case_id}, res)
        return res

    eff_constraints = ctx.deps.constraints
    if constraints_json is not None and constraints_json.strip():
        try:
            eff_constraints = ExtractedCaseConstraints.model_validate_json(constraints_json)
        except ValidationError as exc:
            errs = [f"Invalid constraints_json: {exc}"]
            ctx.deps.last_simulation_errors = errs
            res = {"valid": False, "errors": errs}
            ctx.deps.log_tool("simulate_allocation_and_test", {"case_id": draft_plan.case_id}, res)
            return res

    errors = verify_plan_tier1(draft_plan, ctx.deps.bundle, eff_constraints)
    warnings = _detect_omitted_constraint_clauses(ctx.deps.bundle, eff_constraints)
    ctx.deps.last_simulation_errors = errors
    res = {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}
    ctx.deps.log_tool(
        "simulate_allocation_and_test",
        {"case_id": draft_plan.case_id, "allocations": len(draft_plan.allocations_json)},
        res,
    )
    return res


def _detect_omitted_constraint_clauses(
    bundle: dict[str, Any],
    constraints: ExtractedCaseConstraints | None,
) -> list[str]:
    """Opt-Verifier clause check: warn if request/limits mention structural constraints omitted from constraints_json."""
    clauses = [str(bundle.get("request", {}).get("question") or "")]
    clauses.extend(
        str(lim.get("reason") or "")
        for lim in bundle.get("active_ad_limits", [])
        if lim.get("reason")
    )
    combined = "\n".join(clauses)
    warnings: list[str] = []

    if re.search(
        r"\b(?:indivisible|full block price|whole block|cannot be (?:split|partially funded))\b",
        combined,
        re.I,
    ) and not (constraints and constraints.discrete_blocks):
        warnings.append(
            "question or active ad_limits.reason specifies an indivisible block, but `discrete_blocks` was omitted from `constraints_json` (pass it to `run_allocator_tool` and re-run `simulate_allocation_and_test`)."
        )

    if re.search(
        r"\b(?:shared(?: spend)? cap|combined(?: spend)? (?:cap|limit|ceiling|budget)|joint(?: spend)? cap|capped together|across both (?:ads|variants|placements))\b",
        combined,
        re.I,
    ) and not (constraints and constraints.shared_caps):
        warnings.append(
            "question or active ad_limits.reason specifies a shared multi-ad cap, but `shared_caps` was omitted from `constraints_json` (pass it to `run_allocator_tool` and re-run `simulate_allocation_and_test`)."
        )

    if re.search(
        r"\b(?:require\s+at\s+least\s+\d+\s+confirmed\s+outcomes?|at\s+least\s+\d+\s+confirmed\s+(?:outcomes?|orders?|conversions?|events?)|minimum\s+(?:of\s+)?\d+\s+confirmed\s+(?:outcomes?|orders?))\b",
        combined,
        re.I,
    ) and (constraints is None or constraints.min_confirmed_outcomes is None):
        warnings.append(
            "question or active ad_limits.reason specifies a minimum confirmed-outcome floor, but `min_confirmed_outcomes` was omitted from `constraints_json` (pass it to `run_allocator_tool` and re-run `simulate_allocation_and_test`)."
        )

    return warnings
