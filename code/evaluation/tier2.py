"""Tier 2 Typed-Rubric LLM-as-a-Judge evaluator (strands-evals & DeepEval G-Eval pattern)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, PromptedOutput

from agent.prompts import (
    MAX_PROMPT_CHARS,
    _lean_report_item,
    _trunc,
    compact_payload,
    tabularize_deliveries,
    trim_creative_profiles,
)
from config import (
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    build_pydantic_ai_model,
    call_with_backoff,
)
from evaluation.schemas import JudgeRubricVerdict, Tier1CaseResult
from media.schemas import CreativeIndexEntry
from schemas.contracts import CampaignPlanRow

JUDGE_SYSTEM_PROMPT = """You are a strict, fair marketing agency QA auditor grading an AI agent's campaign budget plan.
Evaluate ONLY against the supplied evidence bundle (`eligible_scopes`, `ineligible_scopes`, `ads`, `campaign_brief`, `active_ad_limits`, `scheduled_future_limits`, `deliveries_summary`, `ab_tests`, `peer_evidence`, `creatives`), agent tool trace, and Tier 1 verification output.

BEHAVIORAL ANCHORS (CRITICAL—READ BEFORE GRADING):
- NEW ALLOCATION vs. HISTORICAL SPEND: `eligible_scopes[].max_spend_usd` and `active_ad_limits[].max_spend_usd` are the forward-looking budget caps! Allocating up to `min(budget_usd, scope.max_spend_usd, active_ad_limit.max_spend_usd)` is VALID and EXPECTED even when higher than historical `delivery_report.spend_usd` (e.g., allocating $73 cap after a $64 historical delivery is NOT a `budget_mismatch`).
- HISTORICAL METRICS: `decision_metrics_json[].spend_usd` and `qualifying_outcomes` record the historical delivery figures at `as_of` (used to calculate historical CPA / net value / rates), NOT the new allocation amount.
- NET VALUE FORMULA: For `objective="net_value"`, `net_value = qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd` (with `incentive_cost_usd = 0` when null/omitted). Verify against this exact formula (NEVER `outcomes * outcome_value_usd` without subtracting `spend_usd`).
- TIER 1 STATUS & EXACT DELIVERY LOOKUP: When `tier1_result.passed = true`, DB delivery statuses (`confirmed` vs. `pending`), eligibility, caps, and guardrails are already deterministically verified. Always look up each `delivery_id` by exact `(delivery_id, ad_id, scope_id)` in `deliveries_summary`, and never attribute another ad's or another scope's pending report to a confirmed delivery.
- CONDITIONAL N/A APPLICABILITY:
  * Set `ab_and_peer_reasoning.applicable = false` (`passed = true`, `score = 5`) when `ab_tests` is empty AND `peer_evidence` is empty (or not referenced in `question`) AND `question` does not ask for an A/B comparison, confounding check, or peer benchmark. Do NOT penalize non-test budget allocation cases for omitting A/B or peer prose!
  * Set `creative_actionability.applicable = false` (`passed = true`, `score = 5`) when `creative_recommendations_json` is `[]` AND `question` does not ask for a creative edit, visual/copy inspection, creative brief, or follow-up creative test.
- ABSTENTION / DECISION-CHANGE TRIGGERS: Require explicit decision-change triggers when there is unallocated budget due to pending/blocked/unproven options, or when `question` asks what would change the plan. When budget is fully allocated up to eligible caps with no pending options, cap/guardrail adherence is sufficient.

Output a structured `JudgeRubricVerdict` grading these 4 dimensions (`applicable`, `passed`, `score` 1–5, concise cited `justification`):
1. `evidence_grounding`: Are all claimed counts, rates, scope caps, platform/channel facts, unit values, copy quotes, visual details, and video timestamps supported by the supplied bundle (including `eligible_scopes`, `ineligible_scopes`, `ads`, `campaign_brief`, `active_ad_limits`, `deliveries_summary`, `creatives`)?
2. `ab_and_peer_reasoning` (conditional): If applicable (`ab_tests` present, `peer` referenced, or comparison/isolation asked), did the plan analyze A/B isolation vs. confounding, multi-delivery pooling, and treat peer ads strictly as non-allocatable benchmarks?
3. `decision_and_abstention_quality`: Did the plan respect caps/eligibility/pending statuses, leave unsupported spend unallocated, and explain what new evidence or test result would change the decision when applicable?
4. `creative_actionability` (conditional): If creative edits or follow-up tests are requested or recommended, are they specific (exact timestamps `MM:SS–MM:SS`, slide numbers, copy/CTA, fixed vs. varied elements, decision rule, test budget/timing feasibility)?

CONSISTENCY RULE: Only set `overall_passed=false` if one or more `applicable=true` dimensions have `passed=false`. Only emit `FailureMode` tags corresponding to actual failed `applicable=true` dimensions (never emit `ab_confounding_miss` or `creative_ungrounded` when that dimension is `applicable=false` or `passed=true`)."""


def build_judge_agent(
    *,
    model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    retries: int = 2,
) -> Agent[None, JudgeRubricVerdict]:
    cfg = config or ModelRoutingConfig.from_env()
    resolved_model = model if model is not None else build_pydantic_ai_model(
        cfg.judge_model, cfg.judge_fallback_model or cfg.fallback_model, cfg
    )
    return Agent(
        resolved_model,
        output_type=PromptedOutput(JudgeRubricVerdict),
        system_prompt=JUDGE_SYSTEM_PROMPT,
        retries=retries,
    )


def build_judge_prompt(
    *,
    plan: CampaignPlanRow,
    bundle: dict[str, Any],
    tier1: Tier1CaseResult,
    creative_cache: dict[str, CreativeIndexEntry],
    trace: dict[str, Any] | None = None,
) -> str:
    """Build complete, deduplicated judge payload mirroring all evidence the agent saw within TPM limits."""
    # Detailed multimodal profiles for ads referenced in deliveries, plan, or peer evidence; deduplicated by media path
    referenced_ads = (
        {d["ad_id"] for d in bundle["deliveries"]}
        | {a.ad_variant_id for a in plan.allocations_json}
        | {d.ad_variant_id for d in plan.decision_metrics_json}
        | {c.ad_variant_id for c in plan.creative_recommendations_json if c.ad_variant_id}
        | {p["ad_id"] for p in bundle.get("peer_evidence", [])}
    )
    creative_profiles: dict[str, dict[str, Any]] = {}
    seen_media_keys: dict[tuple[str, ...], str] = {}
    ads_summary: dict[str, dict[str, Any]] = {}
    for aid, ad in bundle["ads"].items():
        mpaths = tuple(ad.get("media_paths") or [])
        mref: str | None = None
        if mpaths:
            mref = mpaths[0] if len(mpaths) == 1 else f"{mpaths[0]} (+{len(mpaths) - 1} slides)"
            if aid in referenced_ads and mpaths not in seen_media_keys and aid in creative_cache:
                seen_media_keys[mpaths] = mref
                ce = creative_cache[aid]
                creative_profiles[mref] = compact_payload(
                    {
                        "media_type": ce.media_type,
                        "language_detected": ce.language_detected,
                        "on_screen_text_verbatim": ce.on_screen_text_verbatim,
                        "named_locations_or_brands": ce.named_locations_or_brands,
                        "visual_summary": ce.visual_summary,
                        "hook_0_to_3s": ce.hook_0_to_3s,
                        "cta_visual_and_timestamp": ce.cta_visual_and_timestamp,
                        "segments": [s.model_dump(mode="json") for s in ce.segments],
                        "slides": [s.model_dump(mode="json") for s in ce.slides],
                    }
                )
        ads_summary[aid] = compact_payload(
            {
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_ref": mref,
            }
        )

    req = bundle["request"]
    brief = bundle["brief"]
    payload = compact_payload(
        {
            "case_id": plan.case_id,
            "request": {
                "campaign_id": req["campaign_id"],
                "as_of": req["as_of"],
                "decision_deadline": req.get("decision_deadline"),
                "budget_usd": req["budget_usd"],
                "objective": req["objective"],
                "success_event": req["success_event"],
                "outcome_value_usd": req.get("outcome_value_usd") or None,
                "incentive_cost_usd": req.get("incentive_cost_usd") or None,
                "secondary_metric": req["secondary_metric"],
                "secondary_operator": req["secondary_operator"],
                "secondary_limit_pct": req["secondary_limit_pct"],
                "question": req["question"],
            },
            "campaign_brief": {
                "title": brief["title"],
                "testing_allowance_text": brief["testing_allowance_text"],
                "decision_deadline_text": brief["decision_deadline_text"],
            },
            "eligible_scopes": [
                _lean_report_item(s, drop_keys=("case_id", "eligible", "country", "device"))
                for s in bundle["eligible_scopes"]
            ],
            "ineligible_scopes": [
                _lean_report_item(s, drop_keys=("case_id", "country", "device"))
                for s in bundle["ineligible_scopes"]
            ],
            "ads": ads_summary,
            "active_ad_limits": [compact_payload(l) for l in bundle["active_ad_limits"]],
            "scheduled_future_limits": [compact_payload(l) for l in bundle["scheduled_future_limits"]],
            "ab_tests": {cid: [compact_payload(r) for r in rows] for cid, rows in bundle["ab_tests"].items()},
            "peer_evidence": [
                {
                    "delivery_id": p["delivery_id"],
                    "scope_id": p["scope_id"],
                    "ad_id": p["ad_id"],
                    "brand": p.get("brand"),
                    "region": p.get("region"),
                    "platform": p.get("platform"),
                    "channel": p.get("channel"),
                    "spend_usd": p.get("spend_usd"),
                    "outcomes": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in p.get("outcomes", [])],
                    "funnels": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in p.get("funnels", [])],
                    "secondary_reports": [_lean_report_item(s, drop_keys=("delivery_id",)) for s in p.get("secondary_reports", [])],
                }
                for p in bundle.get("peer_evidence", [])
            ],
            "deliveries_summary": [
                {
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "ad_id": d["ad_id"],
                    "delivery_date": d.get("delivery_date"),
                    "spend_usd": d["spend_usd"],
                    "outcomes": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in d.get("outcomes", [])],
                    "funnels": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in d.get("funnels", [])],
                    "secondary_reports": [_lean_report_item(s, drop_keys=("delivery_id",)) for s in d.get("secondary_reports", [])],
                    "video_segments": [_lean_report_item(v, drop_keys=("delivery_id",)) for v in d.get("video_segments", [])],
                }
                for d in bundle["deliveries"]
            ],
            "creatives": creative_profiles,
            "tier1_result": {
                "passed": tier1.passed,
                "errors": tier1.errors,
                "warnings": tier1.warnings,
            },
            "trace_summary": {
                "tools_called": tier1.tools_called,
                "repair_rounds": tier1.repair_rounds,
                "model_retries": tier1.model_retries,
            }
            if trace is not None
            else None,
            "candidate_plan": plan.model_dump(mode="json"),
        }
    )
    header = (
        "Audit the candidate plan against the complete case bundle and return a `JudgeRubricVerdict` JSON object.\n\n"
        "AUDIT_PAYLOAD_JSON:\n"
    )

    def _render(p: dict[str, Any]) -> str:
        return f"{header}{json.dumps(p, separators=(',', ':'), ensure_ascii=False)}"

    rendered = _render(payload)
    if len(rendered) <= MAX_PROMPT_CHARS:
        return rendered

    # Stage 1: trim verbose creative prose only (never drop IDs, limits, scopes, outcomes, or A/B rows)
    if "creatives" in payload:
        payload["creatives"] = trim_creative_profiles(creative_profiles, level=1)
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return rendered

    # Stage 2: condense creative profiles to timestamps/slide counts/language/CTA
    if "creatives" in payload:
        payload["creatives"] = trim_creative_profiles(creative_profiles, level=2)
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return rendered

    # Stage 3: losslessly pack multi-delivery / peer rows without repeated JSON key names
    if payload.get("deliveries_summary"):
        payload["deliveries_summary"] = tabularize_deliveries(payload["deliveries_summary"], is_peer=False)
    if payload.get("peer_evidence"):
        payload["peer_evidence"] = tabularize_deliveries(payload["peer_evidence"], is_peer=True)
    rendered = _render(payload)
    if len(rendered) <= MAX_PROMPT_CHARS:
        return rendered

    # Stage 4: ultra-safety valve on creative & ad_copy prose (preserving all IDs and structured data)
    if "creatives" in payload:
        payload["creatives"] = trim_creative_profiles(creative_profiles, level=3)
    for copy_lim in (120, 60, 0):
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return rendered
        if "ads" in payload:
            payload["ads"] = {
                aid: compact_payload({**ad, "ad_copy": _trunc(ad.get("ad_copy"), copy_lim) if copy_lim else None})
                for aid, ad in payload["ads"].items()
            }
    rendered = _render(payload)
    if len(rendered) > MAX_PROMPT_CHARS and "creatives" in payload:
        payload.pop("creatives", None)
        rendered = _render(payload)
    return rendered


def evaluate_case_tier2(
    *,
    plan: CampaignPlanRow,
    bundle: dict[str, Any],
    tier1: Tier1CaseResult,
    creative_cache: dict[str, CreativeIndexEntry],
    trace: dict[str, Any] | None = None,
    judge_agent: Agent[None, JudgeRubricVerdict] | None = None,
    model: Any | None = None,
    config: ModelRoutingConfig | None = None,
    throttler: ProviderRPMThrottler | None = None,
    tracker: UsageTracker | None = None,
    checkpoint_dir: Path | None = None,
    force: bool = False,
) -> JudgeRubricVerdict:
    """Run (or load cached checkpoint for) Tier 2 LLM-as-a-Judge evaluation."""
    if checkpoint_dir is not None and not force:
        ckpt = checkpoint_dir / f"{plan.case_id}.json"
        if ckpt.is_file():
            raw = json.loads(ckpt.read_text(encoding="utf-8"))
            verdict = JudgeRubricVerdict.model_validate(raw["verdict"])
            ck_usage = raw.get("usage") or {}
            if tracker is not None and ck_usage:
                tracker.record(
                    raw.get("model") or (config.judge_model if config else "judge"),
                    input_tokens=int(ck_usage.get("input_tokens", 0) or 0),
                    output_tokens=int(ck_usage.get("output_tokens", 0) or 0),
                    case_id=plan.case_id,
                    calls=int(ck_usage.get("requests", 1) or 1),
                )
            return verdict

    cfg = config or ModelRoutingConfig.from_env()
    active_judge = judge_agent or build_judge_agent(model=model, config=cfg)
    active_throttler = throttler or ProviderRPMThrottler(cfg)
    prompt = build_judge_prompt(
        plan=plan,
        bundle=bundle,
        tier1=tier1,
        creative_cache=creative_cache,
        trace=trace,
    )

    def _invoke() -> Any:
        return active_judge.run_sync(prompt)

    result = call_with_backoff(
        _invoke,
        config=cfg,
        throttler=active_throttler if model is None else None,
        model_spec=cfg.judge_model,
    )
    verdict: JudgeRubricVerdict = result.output
    verdict.case_id = plan.case_id

    usage = result.usage
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    reqs = int(getattr(usage, "requests", 1) or 1)
    model_label = str(model) if model is not None else cfg.judge_model

    if tracker is not None:
        tracker.record(
            model_label,
            input_tokens=in_tok,
            output_tokens=out_tok,
            case_id=plan.case_id,
            calls=reqs,
        )

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt = checkpoint_dir / f"{plan.case_id}.json"
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "case_id": plan.case_id,
                    "verdict": verdict.model_dump(mode="json"),
                    "model": model_label,
                    "usage": {"requests": reqs, "input_tokens": in_tok, "output_tokens": out_tok},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(ckpt)

    return verdict
