"""PydanticAI campaign orchestrator with Tier 1 reflection, retries, and trace logging."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext
from pydantic_ai.exceptions import UnexpectedModelBehavior

from agent.prompts import SYSTEM_PROMPT, build_case_prompt
from agent.tools import (
    AgentDeps,
    get_creative_index_tool,
    get_peer_evidence_tool,
    inspect_media_detail_tool,
    run_allocator_tool,
    run_cohort_and_test_math_tool,
    simulate_allocation_and_test,
)
from config import (
    DATASET_DIR,
    TRACES_DIR,
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    _has_provider_api_key,
    build_pydantic_ai_model,
    call_with_backoff,
)
from data.db import build_case_bundle
from math_engine.allocator import verify_plan_tier1
from media.indexer import DEFAULT_INDEX_PATH, MediaInspectorBackend, build_text_only_entry, load_creative_index_cache
from media.schemas import CreativeIndexEntry
from schemas.contracts import CampaignPlanRow

DEFAULT_TRACES_DIR = TRACES_DIR


def build_campaign_agent(
    *,
    model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    retries: int = 3,
) -> Agent[AgentDeps, CampaignPlanRow]:
    """Construct the PydanticAI campaign agent with typed tools and Tier 1 output validation."""
    cfg = config or ModelRoutingConfig.from_env()
    resolved_model = model if model is not None else build_pydantic_ai_model(
        cfg.agent_model, cfg.fallback_model, cfg
    )

    agent: Agent[AgentDeps, CampaignPlanRow] = Agent(
        resolved_model,
        output_type=PromptedOutput(CampaignPlanRow),
        system_prompt=SYSTEM_PROMPT,
        deps_type=AgentDeps,
        retries=retries,
        tools=[
            run_allocator_tool,
            run_cohort_and_test_math_tool,
            get_creative_index_tool,
            inspect_media_detail_tool,
            get_peer_evidence_tool,
            simulate_allocation_and_test,
        ],
    )

    @agent.output_validator
    def _validate_tier1_output(ctx: RunContext[AgentDeps], output: CampaignPlanRow) -> CampaignPlanRow:
        if output.case_id != ctx.deps.case_id:
            raise ModelRetry(f"Output case_id must be '{ctx.deps.case_id}', got '{output.case_id}'.")

        tools_called = [str(t.get("tool")) for t in ctx.deps.tool_trace if t.get("tool")]
        missing_tools: list[str] = []
        if "run_allocator_tool" not in tools_called:
            missing_tools.append("run_allocator_tool")
        math_reason = _requires_cohort_or_test_math(ctx.deps.bundle)
        if math_reason and "run_cohort_and_test_math_tool" not in tools_called:
            missing_tools.append(f"run_cohort_and_test_math_tool ({math_reason})")
        if "simulate_allocation_and_test" not in tools_called:
            missing_tools.append("simulate_allocation_and_test")
        if missing_tools:
            raise ModelRetry(
                "Trajectory invariant failed: you MUST call "
                + " and ".join(missing_tools)
                + " before returning final output (never compute allocations or math in prose)."
            )

        opt_warnings = _get_unresolved_opt_warnings(ctx.deps.tool_trace)
        if opt_warnings:
            raise ModelRetry(
                "Opt-Verifier detected omitted constraint clauses in `simulate_allocation_and_test`:\n- "
                + "\n- ".join(opt_warnings)
                + "\nPass the required constraints via `constraints_json` to `run_allocator_tool`, update the plan, "
                "and re-run `simulate_allocation_and_test` until warnings are cleared."
            )

        errors = verify_plan_tier1(output, ctx.deps.bundle, ctx.deps.constraints)
        ctx.deps.last_simulation_errors = errors
        if errors:
            raise ModelRetry(
                "Plan failed Tier 1 deterministic checks. Fix all errors and revalidate via simulate_allocation_and_test:\n- "
                + "\n- ".join(errors)
            )

        last_alloc_entry = next(
            (
                t
                for t in reversed(ctx.deps.tool_trace)
                if t.get("tool") == "run_allocator_tool"
                and isinstance(t.get("result"), dict)
                and "allocations" in t["result"]
            ),
            None,
        )
        if last_alloc_entry is None:
            raise ModelRetry(
                "No valid `run_allocator_tool` result found. Call `run_allocator_tool` "
                "(pass `constraints_json=null` unless shared_caps, discrete_blocks, min_confirmed_outcomes, "
                "per_ad_contributions, or eligibility_stops apply)."
            )

        last_alloc_res = last_alloc_entry["result"]
        expected_alloc = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): int(a["allocation_usd"])
            for a in last_alloc_res["allocations"]
            if int(a["allocation_usd"]) > 0
        }
        actual_alloc = {
            (a.ad_variant_id, a.scope.scope_id): int(a.allocation_usd)
            for a in output.allocations_json
            if int(a.allocation_usd) > 0
        }
        expected_unalloc = float(last_alloc_res["unallocated_budget_usd"])
        if actual_alloc != expected_alloc or abs(float(output.unallocated_budget_usd) - expected_unalloc) > 0.01:
            raise ModelRetry(
                f"Allocation mismatch vs last `run_allocator_tool` output: expected allocations={expected_alloc} "
                f"and unallocated_budget_usd={expected_unalloc}, got allocations={actual_alloc} and "
                f"unallocated_budget_usd={output.unallocated_budget_usd}. Either copy the exact `run_allocator_tool` "
                "allocations verbatim, or re-run `run_allocator_tool` with explicit `constraints_json` if a brief/ad_limits rule requires a different cap."
            )

        defaults_map = {
            (d["ad_variant_id"], d["scope"]["scope_id"]): d
            for d in (last_alloc_res.get("decision_metrics_defaults") or [])
        }
        dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in output.decision_metrics_json}
        for key in actual_alloc:
            act_row = dm_map.get(key)
            if act_row is None:
                raise ModelRetry(
                    f"`decision_metrics_json` is missing funded placement {key}. Copy `decision_metrics_defaults` verbatim from `run_allocator_tool`."
                )
            def_row = defaults_map.get(key)
            if def_row and (
                (def_row.get("spend_usd") is not None and act_row.spend_usd is None)
                or (def_row.get("qualifying_outcomes") is not None and act_row.qualifying_outcomes is None)
            ):
                raise ModelRetry(
                    f"`decision_metrics_json` for funded placement {key} omitted confirmed historical "
                    f"`spend_usd` or `qualifying_outcomes`. Copy `decision_metrics_defaults` verbatim from `run_allocator_tool`."
                )

        return output

    return agent


def _prepare_creative_summaries(
    bundle: dict[str, Any],
    creative_cache: dict[str, CreativeIndexEntry],
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for ad_id, ad in bundle["ads"].items():
        if ad_id in creative_cache:
            summaries[ad_id] = creative_cache[ad_id].model_dump(mode="json")
        elif not ad.get("media_paths"):
            summaries[ad_id] = build_text_only_entry(ad).model_dump(mode="json")
    return summaries


_STRESS_MATH_RE = re.compile(
    r"\b(?:worst[- ]case|most additional|largest number of .* tolerate|tolerate under the limit|"
    r"failed review with|if one (?:of the|more|additional)|second substitution|"
    r"would still (?:meet|pass|clear)|unresolved (?:checkout|checkouts|cohort|orders?|events?))\b",
    re.I,
)
_TEST_FEASIBILITY_RE = re.compile(
    r"\b(?:approved slot quotes|largest feasible slot|can buy the .* test|settle by|"
    r"by the .* readout|afford with the current balance|shortfall against|"
    r"signed test inventory|setup and settlement|test feasibility|"
    r"fixed reservations yields the larger|book at most one complete block at its signed amount)\b",
    re.I,
)


def _requires_cohort_or_test_math(bundle: dict[str, Any]) -> str | None:
    """Return a concise reason if the request requires cohort stress math or A/B test feasibility math."""
    q = str(bundle.get("request", {}).get("question") or "")
    if _STRESS_MATH_RE.search(q):
        return "cohort stress/tolerance math requested in question"
    if _TEST_FEASIBILITY_RE.search(q):
        return "A/B test feasibility, slot comparison, or settlement-timing math requested in question"
    return None


def _get_unresolved_opt_warnings(tool_trace: list[dict[str, Any]]) -> list[str]:
    last_sim = next(
        (t for t in reversed(tool_trace) if t.get("tool") == "simulate_allocation_and_test"),
        None,
    )
    if not last_sim:
        return []
    res = last_sim.get("result")
    if isinstance(res, dict) and res.get("warnings"):
        return [str(w) for w in res["warnings"]]
    return []


def _has_unresolved_opt_warnings(tool_trace: list[dict[str, Any]]) -> bool:
    return bool(_get_unresolved_opt_warnings(tool_trace))


def solve_case(
    case_id: str,
    *,
    agent: Agent[AgentDeps, CampaignPlanRow] | None = None,
    model: Any | None = None,
    escalation_model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    throttler: ProviderRPMThrottler | None = None,
    tracker: UsageTracker | None = None,
    media_backend: MediaInspectorBackend | None = None,
    creative_cache: dict[str, CreativeIndexEntry] | None = None,
    dataset_dir: Path | None = None,
    traces_dir: Path | None = None,
    run_name: str = "default",
    max_repair_rounds: int = 2,
) -> tuple[CampaignPlanRow, dict[str, Any]]:
    """Solve one marketing request end-to-end with reflection retries, selective escalation, and trace persistence."""
    cfg = config or ModelRoutingConfig.from_env()
    base_data = dataset_dir or DATASET_DIR
    cache = creative_cache if creative_cache is not None else load_creative_index_cache(DEFAULT_INDEX_PATH)
    bundle = build_case_bundle(case_id, base_data)
    creative_summaries = _prepare_creative_summaries(bundle, cache)
    prompt = build_case_prompt(bundle, creative_summaries, dataset_dir=base_data)

    deps = AgentDeps(
        case_id=case_id,
        bundle=bundle,
        creative_cache=cache,
        media_backend=media_backend,
        tracker=tracker,
        dataset_dir=base_data,
    )
    active_agent = agent or build_campaign_agent(model=model, config=cfg)
    active_throttler = throttler or ProviderRPMThrottler(cfg)

    def _run_initial() -> Any:
        return active_agent.run_sync(prompt, deps=deps)

    exhausted_err: UnexpectedModelBehavior | None = None
    result: Any = None
    try:
        result = call_with_backoff(
            _run_initial,
            config=cfg,
            throttler=active_throttler if model is None else None,
            model_spec=cfg.agent_model,
        )
    except UnexpectedModelBehavior as exc:
        exhausted_err = exc

    escalated = False
    escalation_reason: str | None = None
    if result is None:
        escalation_reason = f"exhausted_output_retries: {exhausted_err}"
    elif _has_unresolved_opt_warnings(deps.tool_trace):
        escalation_reason = "unresolved_opt_verifier_warnings"

    can_escalate = escalation_model is not None or (
        model is None
        and agent is None
        and bool(cfg.escalation_model)
        and cfg.escalation_model != cfg.agent_model
        and _has_provider_api_key(str(cfg.escalation_model))
    )
    if escalation_reason is not None and can_escalate:
        esc_spec = str(cfg.escalation_model) if cfg.escalation_model else cfg.agent_model
        esc_resolved = (
            escalation_model
            if escalation_model is not None
            else build_pydantic_ai_model(esc_spec, cfg.fallback_model, cfg)
        )
        esc_agent = build_campaign_agent(model=esc_resolved, config=cfg)
        esc_deps = AgentDeps(
            case_id=case_id,
            bundle=bundle,
            creative_cache=cache,
            media_backend=media_backend,
            tracker=tracker,
            dataset_dir=base_data,
        )

        def _run_escalated() -> Any:
            return esc_agent.run_sync(prompt, deps=esc_deps)

        result = call_with_backoff(
            _run_escalated,
            config=cfg,
            throttler=active_throttler if escalation_model is None else None,
            model_spec=esc_spec,
        )
        deps = esc_deps
        escalated = True
    elif result is None and exhausted_err is not None:
        raise exhausted_err

    plan: CampaignPlanRow = result.output
    tier1_errors = verify_plan_tier1(plan, bundle, deps.constraints)

    # Explicit external repair loop if any Tier 1 error survives (e.g. validator bypassed or custom model)
    repair_round = 0
    while tier1_errors and repair_round < max_repair_rounds:
        repair_round += 1
        repair_prompt = (
            f"Your draft plan for {case_id} still has Tier 1 verification errors:\n- "
            + "\n- ".join(tier1_errors)
            + "\nCall `run_allocator_tool` / `simulate_allocation_and_test` and return a corrected `CampaignPlanRow`."
        )

        def _run_repair() -> Any:
            return active_agent.run_sync(
                repair_prompt,
                deps=deps,
                message_history=result.all_messages(),
            )

        result = call_with_backoff(
            _run_repair,
            config=cfg,
            throttler=active_throttler if model is None else None,
            model_spec=cfg.agent_model,
        )
        plan = result.output
        tier1_errors = verify_plan_tier1(plan, bundle, deps.constraints)

    usage = result.usage
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    reqs = int(getattr(usage, "requests", 1) or 1)
    if escalated:
        model_label = str(escalation_model) if escalation_model is not None else str(cfg.escalation_model)
    else:
        model_label = str(model) if model is not None else cfg.agent_model
    if tracker is not None:
        tracker.record(
            model_label,
            input_tokens=in_tok,
            output_tokens=out_tok,
            case_id=case_id,
            calls=reqs,
        )

    trace_payload: dict[str, Any] = {
        "case_id": case_id,
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_label,
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "repair_rounds": repair_round,
        "tier1_errors": tier1_errors,
        "usage": {
            "requests": reqs,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "tool_trace": deps.tool_trace,
        "messages": json.loads(result.all_messages_json().decode("utf-8")),
        "final_plan": plan.model_dump(mode="json"),
    }

    tdir = (traces_dir or DEFAULT_TRACES_DIR) / run_name
    tdir.mkdir(parents=True, exist_ok=True)
    trace_file = tdir / f"{case_id}.json"
    trace_file.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Append human-readable single-line summary for transcript inspection
    summary_line = (
        f"[{trace_payload['timestamp']}] {case_id} | model={model_label} | "
        f"allocs={len(plan.allocations_json)} unalloc={plan.unallocated_budget_usd} | "
        f"tier1_errors={len(tier1_errors)} | tokens={in_tok + out_tok}\n"
    )
    with (tdir / "transcript.log").open("a", encoding="utf-8", newline="\n") as lf:
        lf.write(summary_line)

    return plan, trace_payload
