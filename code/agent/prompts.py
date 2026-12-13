"""System and lean Turn-1 bundle prompts for the campaign budget allocation agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agent.exemplars import select_structural_exemplar

SYSTEM_PROMPT = """You are a senior marketing agency decision analyst. Given one client campaign request and its evidence bundle at cutoff date `as_of`, output a single validated `CampaignPlanRow` JSON object.

NON-NEGOTIABLE RULES:
1. CUTOFF (`as_of`): Use ONLY evidence visible on or before `as_of` (already pre-filtered in your bundle). Never treat `scheduled_future_limits` (where `effective_on > as_of`) as active today. Never assume future pending reports (`status="pending"`) will pass.
2. ELIGIBILITY, GUARDRAILS & ABSTENTION TRIGGERS:
   - Fund ONLY placements with `eligible == 1` in `eligible_scopes` AND not blocked by `ad_limits.reason` or request eligibility rules.
   - A funded placement MUST have `secondary.status == "confirmed"` AND `secondary.meets_limit == true`.
   - Never fund `peer` ads (`ad_source = "peer"`). Keep them out of `allocations_json` and `decision_metrics_json`; cite them only in `evidence_refs_json` (and `comparisons_json` / `creative_recommendations_json` when relevant).
   - Leave unsupported or capped-out budget in `unallocated_budget_usd` so `sum(allocation_usd) + unallocated_budget_usd == budget_usd`. Whenever any budget is unallocated, a report is pending, or a follow-up test is proposed, explicitly state in `rationale` what settled metric result or cap clearance would change the plan. Answer every sub-question in `question` with exact IDs and counts.
3. METRICS & DETERMINISTIC ALLOCATION (DARA / OPTMYZR PATTERN):
   - ALWAYS call `run_allocator_tool` for EVERY case (even if you expect $0 allocation—pass `constraints_json=null` unless shared caps, discrete blocks, `min_confirmed_outcomes`, per-ad unit contributions, or extra stops apply).
   - NEVER perform budget allocation, discrete block rounding, cap math, or cohort rate arithmetic in prose. Copy `allocations_json`, `unallocated_budget_usd`, and historical `decision_metrics_defaults` (`spend_usd`, `qualifying_outcomes`, `primary`, `secondary`) directly from `run_allocator_tool` (NEVER overwrite `decision_metrics_json.spend_usd` with the new `allocation_usd`), and use `run_cohort_and_test_math_tool` for stress tests, tolerable counts, pooled metrics, discrete block projections, and test cost/deadline math.
   - `allocation_usd` must be integer USD. Round `primary.value` and `secondary.value` to 2 decimal places. Use numeric `0` for confirmed zero; use `null` for `pending` or `unavailable` values (`meets_limit: null`); use `[]` for empty JSON arrays.
   - Parse operational constraints carefully from `question` and `ad_limits.reason` (shared multi-ad caps, indivisible blocks, `min_confirmed_outcomes`, signed per-unit contributions, creative language/visual requirements, test media floors, setup fees, recipient quotas, day-zero delivery+review settlement dates).
4. COMPARATIVE CREATIVE REASONING & A/B COMPARISONS (CREATIVE4U / SOMONITOR / VIDEO HOOK):
   - `comparisons_json`:
     * For completed tests (`status="analyzed"`), include `comparison_id`, `arms`, `varied`, `held_fixed`, and `finding` (explicitly state if multiple variables changed / confounded or if an arm spans multiple deliveries).
     * For proposed tests (`status="proposed"`), set `comparison_id: null`, give `arms`, `varied`, `held_fixed`, `decision_rule`, and when test pricing or a test result deadline is given, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
   - `creative_recommendations_json`: Use `[]` unless the request calls for a creative keep/edit/test or new brief. Perform **pairwise comparative reasoning**: compare variants or peer creatives side-by-side and tie specific micro-level creative elements (the 0–3s/0–5s video hooking period, visual hierarchy, CTA button visibility & timestamp, ordered carousel slide sequence, copy language/cue) directly to macro outcome and secondary-rate shifts. Put exact timestamps (`MM:SS–MM:SS`), slide numbers (`Slide 2`), or verbatim copy in `reference`, and use a real bundle ID (`ad_`, `delivery_`, `ab-test_`, or `video-segment_`) in `source_id` (NEVER synthetic keys or file paths as `source_id`). Call `inspect_media_detail_tool` if the cached creative profile lacks a detail needed to answer the question.
5. CITATIONS & SELF-CHECK:
   - Every ID in `evidence_refs_json` must be an exact ID present in the bundle (`case_`, `scope_`, `delivery_`, `ad_`, `ad-limit_`, `outcome-report_`, `secondary-report_`, `ab-test_`, `video-segment_`).
   - ALWAYS call `simulate_allocation_and_test` passing your draft plan as `draft_plan_json` before outputting your final JSON response, and fix any reported violations.
"""


def compact_payload(obj: Any) -> Any:
    """Recursively omit None values and empty string/list/dict fields while preserving 0, 0.0, and False."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            cv = compact_payload(v)
            if cv is None or cv == "" or cv == [] or cv == {}:
                continue
            cleaned[k] = cv
        return cleaned
    if isinstance(obj, list):
        return [compact_payload(item) for item in obj]
    return obj


def _lean_report_item(item: dict[str, Any], *, drop_keys: tuple[str, ...]) -> dict[str, Any]:
    return compact_payload({k: v for k, v in item.items() if k not in drop_keys})


MAX_PROMPT_CHARS = 21_000


def _trunc(text: Any, limit: int) -> Any:
    if not isinstance(text, str) or len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def trim_creative_profiles(profiles: dict[str, dict[str, Any]], level: int) -> dict[str, dict[str, Any]]:
    """Trim verbose creative prose while preserving IDs, media files, language, brands, CTA, and timestamps."""
    trimmed: dict[str, dict[str, Any]] = {}
    for key, prof in profiles.items():
        if prof.get("status") == "NOT_IN_CACHE_USE_INSPECT_MEDIA_DETAIL_IF_NEEDED":
            trimmed[key] = prof
            continue
        if level == 1:
            slides = [
                compact_payload(
                    {
                        "slide_number": s.get("slide_number"),
                        "on_screen_text": _trunc(s.get("on_screen_text"), 100),
                        "visual_description": _trunc(s.get("visual_description"), 90),
                    }
                )
                for s in prof.get("slides") or []
            ]
            segments = [
                compact_payload(
                    {
                        "segment_start_ms": seg.get("segment_start_ms", seg.get("start_ms")),
                        "segment_end_ms": seg.get("segment_end_ms", seg.get("end_ms")),
                        "visual_description": _trunc(seg.get("visual_description"), 90),
                        "audio_or_captions": _trunc(seg.get("audio_or_captions"), 70),
                        "cta_visible": seg.get("cta_visible"),
                    }
                )
                for seg in prof.get("segments") or []
            ]
            trimmed[key] = compact_payload(
                {
                    "media_type": prof.get("media_type"),
                    "media_files": prof.get("media_files"),
                    "language_detected": prof.get("language_detected"),
                    "on_screen_text_verbatim": _trunc(prof.get("on_screen_text_verbatim"), 160),
                    "named_locations_or_brands": prof.get("named_locations_or_brands"),
                    "product_and_offer_details": _trunc(prof.get("product_and_offer_details"), 140),
                    "cta_visual_and_timestamp": _trunc(prof.get("cta_visual_and_timestamp"), 120),
                    "visual_summary": _trunc(prof.get("visual_summary"), 160),
                    "slides": slides,
                    "hook_0_to_3s": _trunc(prof.get("hook_0_to_3s"), 140),
                    "audio_or_captions_summary": _trunc(prof.get("audio_or_captions_summary"), 120),
                    "segments": segments,
                }
            )
        elif level == 2:
            seg_times = [
                f"{seg.get('segment_start_ms', seg.get('start_ms'))}-{seg.get('segment_end_ms', seg.get('end_ms'))}ms"
                for seg in prof.get("segments") or []
            ]
            trimmed[key] = compact_payload(
                {
                    "media_type": prof.get("media_type"),
                    "media_files": prof.get("media_files"),
                    "language_detected": prof.get("language_detected"),
                    "named_locations_or_brands": prof.get("named_locations_or_brands"),
                    "cta_visual_and_timestamp": _trunc(prof.get("cta_visual_and_timestamp"), 100),
                    "hook_0_to_3s": _trunc(prof.get("hook_0_to_3s"), 100),
                    "visual_summary": _trunc(prof.get("visual_summary"), 100),
                    "slide_count": len(prof.get("slides") or []) or None,
                    "segment_windows": seg_times or None,
                }
            )
        else:
            trimmed[key] = compact_payload(
                {
                    "media_type": prof.get("media_type"),
                    "language_detected": prof.get("language_detected"),
                    "cta_visual_and_timestamp": _trunc(prof.get("cta_visual_and_timestamp"), 60),
                }
            )
    return trimmed


def _cell(val: Any) -> Any:
    return "" if val is None else val


def tabularize_deliveries(items: list[dict[str, Any]], *, is_peer: bool = False) -> dict[str, Any]:
    """Losslessly pack delivery/peer rows without repeating JSON key strings per row."""
    rows: list[list[Any]] = []
    for d in items:
        outcomes = [
            [
                _cell(o.get("report_id")),
                _cell(o.get("event")),
                _cell(o.get("count")),
                _cell(o.get("status")),
                _cell(o.get("reported_on")),
                _cell(o.get("settles_on")),
                _cell(o.get("measurement_definition")),
            ]
            for o in d.get("outcomes") or []
        ]
        funnels = [
            [
                _cell(f.get("report_id")),
                _cell(f.get("event")),
                _cell(f.get("count")),
                _cell(f.get("status")),
                _cell(f.get("reported_on")),
                _cell(f.get("settles_on")),
                _cell(f.get("measurement_definition")),
            ]
            for f in d.get("funnels") or []
        ]
        secs = [
            [
                _cell(s.get("report_id")),
                _cell(s.get("metric")),
                _cell(s.get("numerator")),
                _cell(s.get("denominator")),
                _cell(s.get("window_days")),
                _cell(s.get("status")),
                _cell(s.get("reported_on")),
                _cell(s.get("settles_on")),
            ]
            for s in d.get("secondary_reports") or []
        ]
        if is_peer:
            rows.append(
                [
                    _cell(d.get("delivery_id")),
                    _cell(d.get("scope_id")),
                    _cell(d.get("ad_id")),
                    _cell(d.get("brand")),
                    _cell(d.get("region")),
                    _cell(d.get("platform")),
                    _cell(d.get("channel")),
                    _cell(d.get("delivery_date")),
                    _cell(d.get("spend_usd")),
                    _cell(d.get("impressions")),
                    _cell(d.get("clicks")),
                    outcomes,
                    funnels,
                    secs,
                ]
            )
        else:
            vsegs = [
                [
                    _cell(v.get("segment_report_id")),
                    _cell(v.get("segment_start_ms")),
                    _cell(v.get("segment_end_ms")),
                    _cell(v.get("playbacks_at_start")),
                    _cell(v.get("playbacks_at_end")),
                    _cell(v.get("cta_clicks")),
                    _cell(v.get("reported_on")),
                ]
                for v in d.get("video_segments") or []
            ]
            rows.append(
                [
                    _cell(d.get("delivery_id")),
                    _cell(d.get("scope_id")),
                    _cell(d.get("ad_id")),
                    _cell(d.get("delivery_date")),
                    _cell(d.get("spend_usd")),
                    _cell(d.get("impressions")),
                    _cell(d.get("clicks")),
                    _cell(d.get("interactions")),
                    _cell(d.get("video_starts")),
                    outcomes,
                    funnels,
                    secs,
                    vsegs,
                ]
            )
    if is_peer:
        cols = [
            "delivery_id", "scope_id", "ad_id", "brand", "region", "platform", "channel",
            "delivery_date", "spend_usd", "impressions", "clicks",
            "outcomes[id,event,count,status,reported_on,settles_on,mdef]",
            "funnels[id,event,count,status,reported_on,settles_on,mdef]",
            "secondary[id,metric,num,den,win,status,reported_on,settles_on]",
        ]
    else:
        cols = [
            "delivery_id", "scope_id", "ad_id", "delivery_date", "spend_usd",
            "impressions", "clicks", "interactions", "video_starts",
            "outcomes[id,event,count,status,reported_on,settles_on,mdef]",
            "funnels[id,event,count,status,reported_on,settles_on,mdef]",
            "secondary[id,metric,num,den,win,status,reported_on,settles_on]",
            "video_segments[id,start_ms,end_ms,pb_start,pb_end,cta_clicks,reported_on]",
        ]
    return {"cols": cols, "rows": rows}


def _build_critical_prose_rules(bundle: dict[str, Any]) -> str:
    """Anti-lost-in-the-middle footer repeating active ad_limits.reason and unique measurement_definitions."""
    limit_lines: list[str] = []
    for lim in bundle.get("active_ad_limits", []):
        reason = str(lim.get("reason") or "").strip()
        if not reason:
            continue
        target = lim.get("ad_id") or lim.get("scope_id") or "general"
        eff = lim.get("effective_on") or ""
        limit_lines.append(f"- {lim['limit_id']} ({target}, eff {eff}): {reason}")

    mdef_groups: dict[tuple[str, str], list[str]] = {}
    for prefix, items in (("", bundle.get("deliveries", [])), ("peer:", bundle.get("peer_evidence", []))):
        for item in items:
            aid = str(item.get("ad_id") or "")
            for rep in item.get("outcomes", []) + item.get("funnels", []):
                md = str(rep.get("measurement_definition") or "").strip()
                if md:
                    key = (str(rep.get("event") or ""), md)
                    tag = f"{prefix}{aid}" if aid else f"{prefix}{rep.get('report_id', '')}"
                    if tag not in mdef_groups.setdefault(key, []):
                        mdef_groups[key].append(tag)

    mdef_lines = [
        f"- {ev} ({','.join(tags)}): {md}"
        for (ev, md), tags in mdef_groups.items()
    ]
    parts = [
        "\n\nCRITICAL_PROSE_RULES (VERIFY BEFORE FINALIZING):",
        "- Whenever unallocated_budget_usd > 0, `rationale` MUST explicitly state what specific future evidence, settlement, or cleared constraint would change the plan and unlock the unspent budget.",
        "- For 'next dollar' / remaining-capacity questions, compute remaining scope headroom as `scope.max_spend_usd - proposed allocation_usd` (NEVER `max_spend_usd - historical spend_usd`).",
        "- Before citing any `delivery_id` in `rationale` or `evidence_refs_json`, verify its exact `scope_id` and `region` in `deliveries`—never attribute an ineligible/different region's delivery to an eligible scope.",
    ]
    req_q = str(bundle.get("request", {}).get("question") or "")
    m_floor = re.search(
        r"\b(?:require\s+at\s+least|at\s+least|minimum\s+(?:of\s+)?)\s*(\d+)\s+confirmed\s+(?:outcomes?|orders?)\b",
        req_q,
        re.I,
    )
    if m_floor:
        parts.append(
            f"- Outcome floor detected: pass {{\"min_confirmed_outcomes\": {m_floor.group(1)}}} in `run_allocator_tool(constraints_json=...)`."
        )
    req_obj = str(bundle.get("request", {}).get("objective") or "")
    if req_obj == "net_value" and not bundle.get("request", {}).get("outcome_value_usd"):
        parts.append(
            '- Net-value terms in prose: extract unit contributions from `ad_limits.reason`/`question` and pass `{"per_ad_contributions": {"ad_XX": <val>}}` in `run_allocator_tool(constraints_json=...)`.'
        )
    if limit_lines:
        parts.append("Active ad_limits.reason:\n" + "\n".join(limit_lines))
    if mdef_lines:
        parts.append("Measurement definitions:\n" + "\n".join(mdef_lines))
    return "\n".join(parts)


def build_case_prompt(
    bundle: dict[str, Any],
    creative_summaries: dict[str, dict[str, Any]],
    *,
    dataset_dir: Path | None = None,
    include_exemplar: bool = True,
) -> str:
    """Format the Turn-1 case context cleanly with zero lost evidence and strict <=21K char ceiling."""
    req = bundle["request"]
    brief = bundle["brief"]

    # Deduplicate creative visual/video profiles by actual media path signature (never synthetic media_1 keys)
    creative_profiles: dict[str, dict[str, Any]] = {}
    media_key_by_paths: dict[tuple[str, ...], str] = {}
    ads_compact: dict[str, dict[str, Any]] = {}

    for aid, ad in bundle["ads"].items():
        mpaths = tuple(ad.get("media_paths") or [])
        mkey: str | None = None
        if mpaths:
            if mpaths not in media_key_by_paths:
                mkey = mpaths[0] if len(mpaths) == 1 else f"{mpaths[0]} (+{len(mpaths) - 1} slides)"
                media_key_by_paths[mpaths] = mkey
                cached = creative_summaries.get(aid)
                if cached:
                    creative_profiles[mkey] = compact_payload(
                        {
                            "media_type": cached.get("media_type"),
                            "media_files": cached.get("media_files"),
                            "language_detected": cached.get("language_detected"),
                            "on_screen_text_verbatim": cached.get("on_screen_text_verbatim"),
                            "named_locations_or_brands": cached.get("named_locations_or_brands"),
                            "product_and_offer_details": cached.get("product_and_offer_details"),
                            "cta_visual_and_timestamp": cached.get("cta_visual_and_timestamp"),
                            "visual_summary": cached.get("visual_summary"),
                            "slides": cached.get("slides"),
                            "hook_0_to_3s": cached.get("hook_0_to_3s"),
                            "audio_or_captions_summary": cached.get("audio_or_captions_summary"),
                            "segments": cached.get("segments"),
                        }
                    )
                else:
                    creative_profiles[mkey] = {
                        "media_files": list(mpaths),
                        "status": "NOT_IN_CACHE_USE_INSPECT_MEDIA_DETAIL_IF_NEEDED",
                    }
            else:
                mkey = media_key_by_paths[mpaths]

        ads_compact[aid] = compact_payload(
            {
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_key": mkey,
            }
        )

    deliveries_compact = [
        compact_payload(
            {
                "delivery_id": d["delivery_id"],
                "scope_id": d["scope_id"],
                "ad_id": d["ad_id"],
                "delivery_date": d["delivery_date"],
                "impressions": d.get("impressions"),
                "clicks": d.get("clicks"),
                "interactions": d.get("interactions"),
                "video_starts": d.get("video_starts"),
                "spend_usd": d["spend_usd"],
                "outcomes": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in d.get("outcomes", [])],
                "funnels": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in d.get("funnels", [])],
                "secondary_reports": [_lean_report_item(s, drop_keys=("delivery_id",)) for s in d.get("secondary_reports", [])],
                "video_segments": [_lean_report_item(v, drop_keys=("delivery_id",)) for v in d.get("video_segments", [])],
            }
        )
        for d in bundle["deliveries"]
    ]

    peer_compact = [
        compact_payload(
            {
                "delivery_id": p["delivery_id"],
                "scope_id": p["scope_id"],
                "ad_id": p["ad_id"],
                "brand": p.get("brand"),
                "country": p.get("country"),
                "region": p.get("region"),
                "audience": p.get("audience"),
                "platform": p.get("platform"),
                "channel": p.get("channel"),
                "delivery_date": p.get("delivery_date"),
                "spend_usd": p.get("spend_usd"),
                "impressions": p.get("impressions"),
                "clicks": p.get("clicks"),
                "ad_copy": p.get("ad_copy"),
                "cta": p.get("cta"),
                "media_paths": p.get("media_paths"),
                "outcomes": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in p.get("outcomes", [])],
                "funnels": [_lean_report_item(o, drop_keys=("delivery_id", "stage")) for o in p.get("funnels", [])],
                "secondary_reports": [_lean_report_item(s, drop_keys=("delivery_id",)) for s in p.get("secondary_reports", [])],
            }
        )
        for p in bundle.get("peer_evidence", [])
    ]

    payload = compact_payload(
        {
            "case_id": bundle["case_id"],
            "request": {
                "campaign_id": req["campaign_id"],
                "as_of": req["as_of"],
                "decision_deadline": req["decision_deadline"],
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
                "about": brief["about"],
                "primary_metric_text": brief["primary_metric_text"],
                "qualifying_outcome_text": brief["qualifying_outcome_text"],
                "total_budget_text": brief["total_budget_text"],
                "testing_allowance_text": brief["testing_allowance_text"],
                "decision_deadline_text": brief["decision_deadline_text"],
            },
            "eligible_scopes": [_lean_report_item(s, drop_keys=("case_id", "eligible")) for s in bundle["eligible_scopes"]],
            "ineligible_scopes": [_lean_report_item(s, drop_keys=("case_id",)) for s in bundle["ineligible_scopes"]],
            "active_ad_limits": [compact_payload(l) for l in bundle["active_ad_limits"]],
            "scheduled_future_limits": [compact_payload(l) for l in bundle["scheduled_future_limits"]],
            "deliveries": deliveries_compact,
            "ab_tests": {
                cid: [compact_payload(row) for row in rows]
                for cid, rows in bundle["ab_tests"].items()
            },
            "peer_evidence": peer_compact,
            "ads": ads_compact,
            "creative_profiles": creative_profiles,
        }
    )

    header = (
        "Analyze this campaign case bundle and return the final `CampaignPlanRow` JSON.\n"
        "Call `run_allocator_tool` / `run_cohort_and_test_math_tool` for math, "
        "call `inspect_media_detail_tool` if visual/timestamp verification is needed beyond `creative_profiles`, "
        "and call `simulate_allocation_and_test` (`draft_plan_json`) to verify your draft before returning final JSON.\n\n"
        "CASE_BUNDLE_JSON:\n"
    )
    footer = _build_critical_prose_rules(bundle)
    exemplar_text = select_structural_exemplar(bundle, dataset_dir=dataset_dir) if include_exemplar else None
    exemplar_block = f"\n\n{exemplar_text}" if exemplar_text else ""

    def _render(p: dict[str, Any], *, with_exemplar: bool = False) -> str:
        ex = exemplar_block if with_exemplar else ""
        return f"{header}{json.dumps(p, separators=(',', ':'), ensure_ascii=False)}{ex}{footer}"

    def _finalize(p: dict[str, Any]) -> str:
        if exemplar_block:
            cand = _render(p, with_exemplar=True)
            if len(cand) <= MAX_PROMPT_CHARS:
                return cand
        return _render(p, with_exemplar=False)

    rendered = _render(payload)
    if len(rendered) <= MAX_PROMPT_CHARS:
        return _finalize(payload)

    # Stage 1: trim verbose creative prose only
    if "creative_profiles" in payload:
        payload["creative_profiles"] = trim_creative_profiles(creative_profiles, level=1)
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return _finalize(payload)

    # Stage 2: condense creative profiles further (timestamps/slide counts/language/CTA only)
    if "creative_profiles" in payload:
        payload["creative_profiles"] = trim_creative_profiles(creative_profiles, level=2)
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return _finalize(payload)

    # Stage 3: losslessly pack multi-delivery / peer rows as columnar arrays inside JSON
    if deliveries_compact:
        payload["deliveries"] = tabularize_deliveries(deliveries_compact, is_peer=False)
    if peer_compact:
        payload["peer_evidence"] = tabularize_deliveries(peer_compact, is_peer=True)
    rendered = _render(payload)
    if len(rendered) <= MAX_PROMPT_CHARS:
        return _finalize(payload)

    # Stage 4: ultra-safety valve on creative & ad_copy prose (never drop IDs/limits/scopes/outcomes)
    if "creative_profiles" in payload:
        payload["creative_profiles"] = trim_creative_profiles(creative_profiles, level=3)
    for copy_lim in (120, 60, 0):
        rendered = _render(payload)
        if len(rendered) <= MAX_PROMPT_CHARS:
            return _finalize(payload)
        if "ads" in payload:
            payload["ads"] = {
                aid: compact_payload({**ad, "ad_copy": _trunc(ad.get("ad_copy"), copy_lim) if copy_lim else None})
                for aid, ad in payload["ads"].items()
            }
    return _finalize(payload)
