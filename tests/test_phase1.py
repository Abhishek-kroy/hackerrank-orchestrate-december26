"""Phase 1 exit-gate verification tests."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from config import (
    DATASET_DIR,
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    build_pydantic_ai_model,
    call_with_backoff,
)
from data.briefs import get_campaign_brief, load_all_briefs
from data.db import (
    _dedupe_outcome_reports,
    build_case_bundle,
    get_peer_evidence,
    numeric_id_suffix,
    resolve_media_files,
    split_media_paths,
)
from math_engine.allocator import (
    AllocationCandidate,
    allocate_budget,
    build_candidates_from_bundle,
    verify_plan_tier1,
)
from math_engine.metrics import (
    compute_test_feasibility,
    max_tolerable_events,
    pool_deliveries,
    project_discrete_block,
    stress_test_cohort,
)
from schemas.contracts import (
    CampaignPlanRow,
    DiscreteBlockOption,
    ExtractedCaseConstraints,
    MetricStatus,
    SharedCapRule,
    TestTermsSpec,
)


def test_sample_output_roundtrip_and_tier1_verification() -> None:
    sample_out_path = DATASET_DIR / "sample_output.csv"
    sample_in_path = DATASET_DIR / "sample_marketing_requests.csv"

    with sample_in_path.open("r", encoding="utf-8") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}

    with sample_out_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 37
    for raw in rows:
        plan = CampaignPlanRow.from_csv_dict(raw)
        serialized = plan.to_csv_dict()

        # Verify integer unallocated formatting (no trailing .0)
        assert not serialized["unallocated_budget_usd"].endswith(".0")
        assert json.loads(serialized["allocations_json"]) == json.loads(raw["allocations_json"])
        assert json.loads(serialized["evidence_refs_json"]) == json.loads(raw["evidence_refs_json"])

        bundle = build_case_bundle(plan.case_id)
        plan.validate_budget_reconciliation(float(reqs[plan.case_id]["budget_usd"]))
        tier1_errors = verify_plan_tier1(plan, bundle)
        assert tier1_errors == [], f"{plan.case_id} failed Tier 1 verifier: {tier1_errors}"


def test_snapshot_dedup_numeric_tiebreak_and_settled_zero() -> None:
    # Real case_55: delivery_828 had outcome-report_1660 (NULL, settles 2026-08-18)
    # superseded by outcome-report_1661 (count=0, reported 2026-08-19 == as_of)
    bundle_55 = build_case_bundle("case_55")
    d828 = next(d for d in bundle_55["deliveries"] if d["delivery_id"] == "delivery_828")
    assert len(d828["outcomes"]) == 1
    assert d828["outcomes"][0]["report_id"] == "outcome-report_1661"
    assert d828["outcomes"][0]["count"] == 0
    assert d828["outcomes"][0]["status"] == "confirmed"

    # Real case_01: delivery_04 secondary report has pending on 2026-06-05 (report_05 is 2026-06-08)
    bundle_01 = build_case_bundle("case_01")
    d04 = next(d for d in bundle_01["deliveries"] if d["delivery_id"] == "delivery_04")
    assert len(d04["secondary_reports"]) == 1
    assert d04["secondary_reports"][0]["report_id"] == "secondary-report_04"
    assert d04["secondary_reports"][0]["status"] == "pending"

    # Numeric suffix tie-breaking: report_100 beats report_20 on same date
    assert numeric_id_suffix("outcome-report_100") > numeric_id_suffix("outcome-report_20")
    deduped = _dedupe_outcome_reports(
        [
            {"report_id": "outcome-report_20", "delivery_id": "d1", "event": "ev", "stage": "outcome", "count": 5, "reported_on": "2026-05-01", "settles_on": None},
            {"report_id": "outcome-report_100", "delivery_id": "d1", "event": "ev", "stage": "outcome", "count": 9, "reported_on": "2026-05-01", "settles_on": None},
        ],
        as_of="2026-05-01",
    )
    assert deduped[0]["report_id"] == "outcome-report_100"
    assert deduped[0]["count"] == 9


def test_future_ad_limits_and_raw_reason_preserved() -> None:
    # case_62 (as_of=2026-10-07): ad-limit_139 has effective_on=2026-10-11, reported_on=2026-10-07
    bundle_62 = build_case_bundle("case_62")
    active_ids = {l["limit_id"] for l in bundle_62["active_ad_limits"]}
    future_ids = {l["limit_id"] for l in bundle_62["scheduled_future_limits"]}
    assert "ad-limit_139" not in active_ids
    assert "ad-limit_139" in future_ids

    # case_50 (as_of=2026-01-27): ad-limit_10 (effective 2026-01-26) active, ad-limit_11 (2026-01-28) excluded
    bundle_50 = build_case_bundle("case_50")
    lim_50 = next(l for l in bundle_50["active_ad_limits"] if l["limit_id"] == "ad-limit_10")
    assert lim_50["max_spend_usd"] == 47.0
    assert "agreed media floor is $22" in lim_50["reason"]
    assert all(l["limit_id"] != "ad-limit_11" for l in bundle_50["active_ad_limits"])


def test_peer_exclusion_and_lookup() -> None:
    bundle_33 = build_case_bundle("case_33")
    all_scope_ids = {s["scope_id"] for s in bundle_33["eligible_scopes"] + bundle_33["ineligible_scopes"]}
    delivery_ad_sources = {d["ad_source"] for d in bundle_33["deliveries"]}
    assert "peer" not in delivery_ad_sources
    assert len(bundle_33["peer_evidence"]) >= 1
    peer_brands = {p["brand"] for p in bundle_33["peer_evidence"]}
    assert "Meesho" in peer_brands
    assert all(p["scope_id"] not in all_scope_ids for p in bundle_33["peer_evidence"])

    nb_peers = get_peer_evidence(delivery_ids=["delivery_1977"], as_of="2026-09-27")
    assert len(nb_peers) == 1
    assert nb_peers[0]["brand"] == "New Balance"
    assert nb_peers[0]["outcomes"][0]["measurement_definition"] is not None


def test_ads_carousel_splitting_and_text_only_resolution() -> None:
    conn = sqlite3.connect(DATASET_DIR / "ads.sqlite")
    rows = conn.execute("SELECT ad_id, media_path FROM ads").fetchall()
    conn.close()

    assert len(rows) == 221
    text_only = []
    carousels = {}
    for ad_id, mp in rows:
        parts = split_media_paths(mp)
        resolved = resolve_media_files(parts, DATASET_DIR)
        assert len(resolved) == len(parts)
        if not parts:
            text_only.append(ad_id)
        elif len(parts) > 1:
            carousels[ad_id] = parts

    assert len(text_only) == 8
    assert set(carousels.keys()) == {"ad_33", "ad_36", "ad_103", "ad_104", "ad_106", "ad_153"}
    assert len(carousels["ad_36"]) == 8
    assert len(carousels["ad_103"]) == 3


def test_all_30_briefs_and_bundle_assembly() -> None:
    briefs = load_all_briefs()
    assert len(briefs) == 30
    b3 = get_campaign_brief("campaign_03")
    assert "Starbucks" in b3.title

    bundle_01 = build_case_bundle("case_01")
    assert bundle_01["brief"]["campaign_id"] == "campaign_03"
    assert "ab-test_01" in bundle_01["ab_tests"]
    assert any(len(d["video_segments"]) > 0 for d in bundle_01["deliveries"])


def test_allocator_case26_discrete_blocks_and_shared_caps() -> None:
    # 1. Exact reproduction of case_26 multi-ad/multi-scope caps from bundle
    bundle_26 = build_case_bundle("case_26")
    cands_26 = build_candidates_from_bundle(bundle_26)
    allocs_26, unalloc_26 = allocate_budget(
        budget_usd=float(bundle_26["request"]["budget_usd"]),
        candidates=cands_26,
        objective=bundle_26["request"]["objective"],
    )
    assert unalloc_26 == 0
    got_26 = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in allocs_26}
    assert got_26 == {
        ("ad_120", "scope_70"): 25,
        ("ad_120", "scope_113"): 87,
        ("ad_117", "scope_70"): 50,
    }

    # 2. Discrete indivisible block selection (rejects negative net_value, picks positive block)
    blk_proj_neg = project_discrete_block(
        block_price_usd=135, historical_spend_usd=50, historical_outcomes=5, per_unit_contribution_usd=10.0, incentive_cost_usd=0.55
    )
    assert blk_proj_neg["positive_net_value"] is False
    blk_proj_pos = project_discrete_block(
        block_price_usd=135, historical_spend_usd=50, historical_outcomes=15, per_unit_contribution_usd=8.0, incentive_cost_usd=0.55
    )
    assert blk_proj_pos["projected_outcomes"] == 40
    assert blk_proj_pos["positive_net_value"] is True

    constraints_blk = ExtractedCaseConstraints(
        case_id="test_blk",
        discrete_blocks=[
            DiscreteBlockOption(ad_id="ad_a", scope_id="scope_1", block_price_usd=135),
            DiscreteBlockOption(ad_id="ad_b", scope_id="scope_1", block_price_usd=135),
        ],
    )
    blk_cands = [
        AllocationCandidate(
            ad_variant_id="ad_a", scope_id="scope_1", spend_usd=50, qualifying_outcomes=5,
            primary_value=-40, primary_status=MetricStatus.confirmed, secondary_value=2.0,
            secondary_status=MetricStatus.confirmed, meets_secondary_limit=True, eligible=True,
            is_discrete_block=True, block_price_usd=135, projected_net_value=blk_proj_neg["net_value_usd"],
        ),
        AllocationCandidate(
            ad_variant_id="ad_b", scope_id="scope_1", spend_usd=50, qualifying_outcomes=15,
            primary_value=163, primary_status=MetricStatus.confirmed, secondary_value=2.0,
            secondary_status=MetricStatus.confirmed, meets_secondary_limit=True, eligible=True,
            is_discrete_block=True, block_price_usd=135, projected_net_value=blk_proj_pos["net_value_usd"],
        ),
    ]
    alloc_blk, unalloc_blk = allocate_budget(
        budget_usd=135, candidates=blk_cands, objective="net_value", constraints=constraints_blk
    )
    assert len(alloc_blk) == 1
    assert alloc_blk[0].ad_variant_id == "ad_b"
    assert alloc_blk[0].allocation_usd == 135
    assert unalloc_blk == 0

    # 3. Shared multi-ad cap (e.g. case_82: ad_135 + ad_136 <= 110 out of budget 125)
    constraints_shared = ExtractedCaseConstraints(
        case_id="test_shared",
        shared_caps=[SharedCapRule(ad_ids=["ad_135", "ad_136"], max_shared_spend_usd=110)],
    )
    shared_cands = [
        AllocationCandidate(
            ad_variant_id="ad_135", scope_id="scope_1", spend_usd=50, qualifying_outcomes=20,
            primary_value=2.5, primary_status=MetricStatus.confirmed, secondary_value=4.0,
            secondary_status=MetricStatus.confirmed, meets_secondary_limit=True, eligible=True,
            effective_cap_usd=125, efficiency_per_dollar=0.4,
        ),
        AllocationCandidate(
            ad_variant_id="ad_136", scope_id="scope_1", spend_usd=50, qualifying_outcomes=10,
            primary_value=5.0, primary_status=MetricStatus.confirmed, secondary_value=4.0,
            secondary_status=MetricStatus.confirmed, meets_secondary_limit=True, eligible=True,
            effective_cap_usd=125, efficiency_per_dollar=0.2,
        ),
    ]
    alloc_sh, unalloc_sh = allocate_budget(
        budget_usd=125, candidates=shared_cands, objective="cost_per_outcome", constraints=constraints_shared
    )
    assert sum(a.allocation_usd for a in alloc_sh) == 110
    assert alloc_sh[0].ad_variant_id == "ad_135"
    assert unalloc_sh == 15


def test_metrics_helpers_stress_pooling_and_feasibility() -> None:
    # Max tolerable late orders under 6% for cohort 24 -> floor(0.06 * 24) = 1
    assert max_tolerable_events(denominator=24, operator="<=", limit_pct=6.0) == 1

    # Stress test +1 return: 1/16 = 6.25% -> 2/16 = 12.5% fails <= 9%
    st = stress_test_cohort(numerator=1, denominator=16, delta_numerator=1, operator="<=", limit_pct=9.0)
    assert st["original_meets_limit"] is True
    assert st["new_meets_limit"] is False

    # Pool case_06 US + Canada (eligible scopes: spend 51+54=105, outcomes 18+19=37 -> 2.84)
    bundle_06 = build_case_bundle("case_06")
    ad27_delivs = [d for d in bundle_06["deliveries"] if d["ad_id"] == "ad_27"]
    pooled = pool_deliveries(
        ad27_delivs,
        objective="cost_per_outcome",
        success_event=bundle_06["request"]["success_event"],
        secondary_metric=bundle_06["request"]["secondary_metric"],
        secondary_operator="<=",
        secondary_limit_pct=7.0,
        eligible_only=True,
    )
    assert pooled["spend_usd"] == 105.0
    assert pooled["qualifying_outcomes"] == 37
    assert pooled["primary"].value == 2.84

    # Day-zero test feasibility (ad-limit_10 pattern)
    terms = TestTermsSpec(
        slot_date="2026-01-28",
        media_floor_per_arm_usd=22.0,
        setup_fee_usd=6.0,
        num_arms=2,
        recipients_per_arm=15,
        available_recipients_per_arm=34,
        daily_capacity_per_arm=18,
        delivery_days=1,
        review_days=2,
        start_date_is_day_zero=True,
        result_deadline="2026-01-31",
    )
    feas = compute_test_feasibility(terms, available_budget_usd=60.0)
    assert feas["estimated_cost_usd"] == 50.0
    assert feas["fits_budget"] is True
    assert feas["result_date"] == "2026-01-31"
    assert feas["fits_deadline"] is True


def test_config_throttler_and_usage_report() -> None:
    cfg = ModelRoutingConfig.from_env()
    throttler = ProviderRPMThrottler(cfg)
    assert throttler.acquire(cfg.agent_model) == 0.0

    tracker = UsageTracker(config=cfg)
    tracker.record("google-gla:gemini-2.5-flash", input_tokens=1000, output_tokens=200, case_id="case_01")
    tracker.record("groq:llama-3.3-70b-versatile", input_tokens=500, output_tokens=100, case_id="case_01")
    md = tracker.render_usage_report_md(num_requests=1)
    assert "gemini-2.5-flash" in md
    assert "llama-3.3-70b-versatile" in md
    assert "Average Tokens per Request:" in md


def test_build_pydantic_ai_model_fallback_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.models.fallback import FallbackModel

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Without GROQ_API_KEY, returns normalized primary model directly instead of crashing FallbackModel
    no_fb = build_pydantic_ai_model("google-gla:gemini-3.8-flash", "groq:llama-3.3-70b-versatile")
    assert no_fb == "google:gemini-3.8-flash"

    # With GROQ_API_KEY set, attaches FallbackModel cleanly via pydantic_ai.models.fallback
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq-key")
    with_fb = build_pydantic_ai_model("google:gemini-3.8-flash", "groq:llama-3.3-70b-versatile")
    assert isinstance(with_fb, FallbackModel)

    # Mistral fallback & RPM/pricing routing
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    no_mistral_fb = build_pydantic_ai_model("groq:openai/gpt-oss-120b", "mistral:mistral-large-latest")
    assert no_mistral_fb == "groq:openai/gpt-oss-120b"
    monkeypatch.setenv("MISTRAL_API_KEY", "dummy-mistral-key")
    with_mistral_fb = build_pydantic_ai_model("groq:openai/gpt-oss-120b", "mistral:mistral-large-latest")
    assert isinstance(with_mistral_fb, FallbackModel)

    cfg = ModelRoutingConfig.from_env()
    assert cfg.rpm_for_model("mistral:mistral-large-latest") == cfg.rpm_limit_mistral
    assert cfg.rpm_for_model("nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b") == cfg.rpm_limit_nvidia
    assert cfg.rpm_for_model("google:gemini-3.1-flash-lite") == cfg.rpm_limit_google
    assert cfg.pricing_for_model("mistral:mistral-large-latest")["input_per_1m"] > 0
    assert cfg.pricing_for_model("google:gemini-3.1-flash-lite")["output_per_1m"] > 0
    assert cfg.pricing_for_model("nvidia:openai/gpt-oss-120b")["input_per_1m"] == 0.15

    # NVIDIA NIM OpenAI-compatible routing + key guard
    from pydantic_ai.models.openai import OpenAIChatModel

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    no_nv_fb = build_pydantic_ai_model("groq:openai/gpt-oss-120b", "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert no_nv_fb == "groq:openai/gpt-oss-120b"
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-dummy-test-key")
    nv_model = build_pydantic_ai_model("nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert isinstance(nv_model, OpenAIChatModel)
    assert nv_model.model_name == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nv_fb = build_pydantic_ai_model("groq:openai/gpt-oss-120b", "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert isinstance(nv_fb, FallbackModel)

    # Kilo Gateway (:free works without KILO_API_KEY, uses anonymous fallback)
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    kilo_model = build_pydantic_ai_model("kilo:nvidia/nemotron-3.5-super-vl:free")
    assert isinstance(kilo_model, OpenAIChatModel)
    assert kilo_model.model_name == "nvidia/nemotron-3.5-super-vl:free"
    assert kilo_model.client.timeout == 45.0
    assert kilo_model.client.max_retries == 0
    assert kilo_model.profile.get("supports_json_object_output") is False
    kilo_fb = build_pydantic_ai_model("groq:openai/gpt-oss-120b", "kilo:nvidia/nemotron-3.5-super-vl:free")
    assert isinstance(kilo_fb, FallbackModel)
    assert cfg.rpm_for_model("kilo:nvidia/nemotron-3.5-super-vl:free") == cfg.rpm_limit_kilo
    assert cfg.pricing_for_model("kilo:nvidia/nemotron-3.5-super-vl:free") == {"input_per_1m": 0.0, "output_per_1m": 0.0}


def test_call_with_backoff_fails_fast_on_quota_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.exceptions import FallbackExceptionGroup, ModelQuotaExceededError

    sleeps: list[float] = []
    monkeypatch.setattr("config.time.sleep", lambda s: sleeps.append(s))
    cfg = ModelRoutingConfig(max_retries=5, backoff_min_seconds=1.0, backoff_max_seconds=5.0)

    calls = {"n": 0}

    def raise_quota() -> None:
        calls["n"] += 1
        raise ModelQuotaExceededError("gemini-3.1-flash-lite", "quota exceeded")

    with pytest.raises(ModelQuotaExceededError):
        call_with_backoff(raise_quota, config=cfg)
    assert calls["n"] == 1
    assert sleeps == []

    # FallbackExceptionGroup whose inner errors are all quota errors also fails fast
    calls["n"] = 0

    def raise_group() -> None:
        calls["n"] += 1
        raise FallbackExceptionGroup(
            "all exhausted",
            [ModelQuotaExceededError("gemini-3.1-flash-lite", "daily limit")],
        )

    with pytest.raises(FallbackExceptionGroup):
        call_with_backoff(raise_group, config=cfg)
    assert calls["n"] == 1
    assert sleeps == []


def test_call_with_backoff_logs_retry_warning_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("config.time.sleep", lambda s: sleeps.append(s))
    cfg = ModelRoutingConfig(max_retries=2, backoff_min_seconds=1.5, backoff_max_seconds=5.0)
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("transient timeout")
        return "ok"

    assert call_with_backoff(flaky, config=cfg) == "ok"
    assert sleeps == [1.5]
    err = capsys.readouterr().err
    assert "[retry attempt 1] sleeping 1.5s: TimeoutError: transient timeout" in err


def test_shared_cap_rule_rejects_empty_or_single_entity() -> None:
    from pydantic import ValidationError

    # Empty wildcard SharedCapRule must be rejected
    with pytest.raises(ValidationError, match="at least 2"):
        SharedCapRule(ad_ids=[], scope_ids=[], max_shared_spend_usd=25.0)

    # Single-entity SharedCapRule must be rejected (ad_limits enforces single-ad caps)
    with pytest.raises(ValidationError, match="at least 2"):
        SharedCapRule(ad_ids=["ad_120"], scope_ids=[], max_shared_spend_usd=25.0)

    # 2 distinct entities succeeds cleanly
    valid_rule = SharedCapRule(ad_ids=["ad_120", "ad_121"], scope_ids=[], max_shared_spend_usd=50.0)
    assert valid_rule.max_shared_spend_usd == 50.0
