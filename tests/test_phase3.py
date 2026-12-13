"""Phase 3 offline exit-gate tests (agent loop, self-check repair, checkpointing, CSV output)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent.orchestrator import solve_case
from agent.runner import run_batch
from config import DATASET_DIR, ModelRoutingConfig
from data.db import build_case_bundle
from math_engine.allocator import verify_plan_tier1
from schemas.contracts import OUTPUT_CSV_COLUMNS, CampaignPlanRow


def _load_sample_plan(case_id: str) -> dict[str, Any]:
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["case_id"] == case_id:
                return CampaignPlanRow.from_csv_dict(r).model_dump(mode="json")
    raise KeyError(case_id)


def _output_text(payload: dict[str, Any]) -> ModelResponse:
    # With PromptedOutput, PydanticAI parses JSON returned in a TextPart (even inside markdown fences)
    return ModelResponse(parts=[TextPart(json.dumps(payload))])


def test_end_to_end_case_with_tools_and_csv_format(tmp_path: Path) -> None:
    sample_26 = _load_sample_plan("case_26")
    calls_seen: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Step 1: call run_allocator_tool
        if len(messages) == 1:
            calls_seen.append("run_allocator_tool")
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        # Step 2: call simulate_allocation_and_test on valid draft JSON string
        if len(messages) == 3:
            calls_seen.append("simulate_allocation_and_test")
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(sample_26)})]
            )
        # Step 3: emit final CampaignPlanRow JSON text for PromptedOutput
        calls_seen.append("final_result")
        return _output_text(sample_26)

    out_csv = tmp_path / "output.csv"
    usage_md = tmp_path / "usage_report.md"
    ckpt_dir = tmp_path / "checkpoints"
    trace_dir = tmp_path / "traces"

    summary = run_batch(
        dataset="sample",
        case_ids=["case_26"],
        run_name="unit",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoints_dir=ckpt_dir,
        traces_dir=trace_dir,
        model=FunctionModel(fn),
    )
    assert summary["total_cases"] == 1
    assert summary["executed"] == 1
    assert calls_seen == ["run_allocator_tool", "simulate_allocation_and_test", "final_result"]

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["case_id"] == "case_26"
    assert rows[0]["unallocated_budget_usd"] == "0"
    allocs = json.loads(rows[0]["allocations_json"])
    assert {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in allocs} == {
        ("ad_120", "scope_70"): 25,
        ("ad_120", "scope_113"): 87,
        ("ad_117", "scope_70"): 50,
    }

    trace_file = trace_dir / "unit" / "case_26.json"
    assert trace_file.is_file()
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace["tier1_errors"] == []
    assert [t["tool"] for t in trace["tool_trace"]] == ["run_allocator_tool", "simulate_allocation_and_test"]
    assert (trace_dir / "unit" / "transcript.log").is_file()
    assert usage_md.is_file()


def test_self_check_repair_loop_catches_bad_draft_and_repairs(tmp_path: Path) -> None:
    from math_engine.allocator import build_candidates_from_bundle, build_decision_metric_defaults

    valid_01 = _load_sample_plan("case_01")
    defs = {
        (d["ad_variant_id"], d["scope"]["scope_id"]): d
        for d in build_decision_metric_defaults(build_candidates_from_bundle(build_case_bundle("case_01")))
    }
    for dm in valid_01["decision_metrics_json"]:
        key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
        if key in defs:
            dm["spend_usd"] = defs[key]["spend_usd"]
            dm["qualifying_outcomes"] = defs[key]["qualifying_outcomes"]

    broken_01 = json.loads(json.dumps(valid_01))
    # Inject over-cap + budget mismatch + fabricated citation
    broken_01["allocations_json"][0]["allocation_usd"] = 999
    broken_01["evidence_refs_json"].append({"source_id": "ad-limit_9999", "detail": "Fabricated"})

    attempt = {"count": 0}
    seen_retry_prompts: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempt["count"] += 1
        if attempt["count"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if attempt["count"] == 2:
            # Call simulate_allocation_and_test with broken plan JSON string to verify tool feedback
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(broken_01)})]
            )
        if attempt["count"] == 3:
            # Intentionally return broken plan to trigger PydanticAI @output_validator ModelRetry
            return _output_text(broken_01)
        # Attempt 4: inspect validator retry feedback and return valid repaired plan
        seen_retry_prompts.append(str(messages[-1]))
        return _output_text(valid_01)

    plan, trace = solve_case(
        "case_01",
        model=FunctionModel(fn),
        traces_dir=tmp_path / "traces",
        run_name="repair_test",
    )
    assert attempt["count"] == 4
    assert any("Tier 1 deterministic checks" in txt for txt in seen_retry_prompts)
    assert trace["tier1_errors"] == []
    assert verify_plan_tier1(plan, build_case_bundle("case_01")) == []
    assert trace["tool_trace"][1]["result"]["valid"] is False
    assert len(trace["tool_trace"][1]["result"]["errors"]) >= 2


def test_checkpoint_resume_and_usage_tracker(tmp_path: Path) -> None:
    from math_engine.allocator import build_candidates_from_bundle, build_decision_metric_defaults

    plan_01 = _load_sample_plan("case_01")
    defs_01 = {
        (d["ad_variant_id"], d["scope"]["scope_id"]): d
        for d in build_decision_metric_defaults(build_candidates_from_bundle(build_case_bundle("case_01")))
    }
    for dm in plan_01["decision_metrics_json"]:
        key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
        if key in defs_01:
            dm["spend_usd"] = defs_01[key]["spend_usd"]
            dm["qualifying_outcomes"] = defs_01[key]["qualifying_outcomes"]

    plans_by_id = {
        "case_01": plan_01,
        "case_26": _load_sample_plan("case_26"),
        "case_06": _load_sample_plan("case_06"),
    }
    invoked_cases: list[str] = []
    stage_by_case: dict[str, int] = {}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_text = str(messages[0])
        matched = next(cid for cid in plans_by_id if f'"case_id":"{cid}"' in prompt_text)
        stage = stage_by_case.get(matched, 0)
        stage_by_case[matched] = stage + 1
        if stage == 0:
            invoked_cases.append(matched)
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if stage == 1:
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(plans_by_id[matched])})]
            )
        return _output_text(plans_by_id[matched])

    out_csv = tmp_path / "output.csv"
    usage_md = tmp_path / "usage_report.md"
    ckpt_dir = tmp_path / "checkpoints"
    trace_dir = tmp_path / "traces"

    # Run 1: case_01 and case_26
    s1 = run_batch(
        dataset="sample",
        case_ids=["case_01", "case_26"],
        run_name="resume",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoints_dir=ckpt_dir,
        traces_dir=trace_dir,
        model=FunctionModel(fn),
    )
    assert s1["executed"] == 2
    assert s1["skipped_from_checkpoint"] == 0
    assert invoked_cases == ["case_01", "case_26"]

    # Run 2: resume with case_01, case_26, case_06 -> must skip first 2 and execute only case_06
    invoked_cases.clear()
    s2 = run_batch(
        dataset="sample",
        case_ids=["case_01", "case_26", "case_06"],
        run_name="resume",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoints_dir=ckpt_dir,
        traces_dir=trace_dir,
        model=FunctionModel(fn),
    )
    assert s2["skipped_from_checkpoint"] == 2
    assert s2["executed"] == 1
    assert invoked_cases == ["case_06"]

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        ids = [r["case_id"] for r in csv.DictReader(f)]
    assert ids == ["case_01", "case_26", "case_06"]

    usage_text = usage_md.read_text(encoding="utf-8")
    assert "**Requests in Run:** 3" in usage_text


def test_math_and_peer_tools_inside_agent(tmp_path: Path) -> None:
    sample_33 = _load_sample_plan("case_33")
    step = {"i": 0}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "run_cohort_and_test_math_tool",
                        {
                            "operation": "max_tolerable",
                            "denominator": 50,
                            "operator": "<=",
                            "limit_pct": 10.0,
                        },
                    )
                ]
            )
        if step["i"] == 3:
            return ModelResponse(
                parts=[ToolCallPart("get_peer_evidence_tool", {"brand": "Meesho"})]
            )
        if step["i"] == 4:
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(sample_33)})]
            )
        return _output_text(sample_33)

    plan, trace = solve_case(
        "case_33",
        model=FunctionModel(fn),
        traces_dir=tmp_path / "traces",
        run_name="peer_math",
    )
    assert plan.case_id == "case_33"
    assert trace["tool_trace"][1]["result"] == {"max_tolerable_events": 5}
    assert any(p["brand"] == "Meesho" for p in trace["tool_trace"][2]["result"])


def test_trajectory_invariant_and_math_drift_rejected_by_output_validator(tmp_path: Path) -> None:
    valid_25 = _load_sample_plan("case_25")
    corrupted_25 = json.loads(json.dumps(valid_25))
    # Corrupt decision_metrics_json spend_usd (50 -> 115) to verify @output_validator catches math drift
    corrupted_25["decision_metrics_json"][0]["spend_usd"] = 115.0

    step = {"i": 0}
    retry_msgs: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step["i"] += 1
        if step["i"] == 1:
            # Attempt 1: skip all tools -> must fail trajectory invariant (including required stress math on case_25)
            return _output_text(valid_25)
        if step["i"] == 2:
            retry_msgs.append(str(messages[-1]))
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if step["i"] == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "run_cohort_and_test_math_tool",
                        {"operation": "stress_test", "numerator": 1, "denominator": 100, "delta_numerator": 1, "operator": "<=", "limit_pct": 5.0},
                    )
                ]
            )
        if step["i"] == 4:
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(valid_25)})]
            )
        if step["i"] == 5:
            # Attempt 2: tools called, but emit corrupted spend_usd -> must trigger math drift retry
            return _output_text(corrupted_25)
        if step["i"] == 6:
            retry_msgs.append(str(messages[-1]))
            return _output_text(valid_25)
        return _output_text(valid_25)

    plan, trace = solve_case(
        "case_25",
        model=FunctionModel(fn),
        traces_dir=tmp_path / "traces",
        run_name="invariant_test",
    )
    assert plan.case_id == "case_25"
    assert trace["tier1_errors"] == []
    assert any("Trajectory invariant failed" in m for m in retry_msgs)
    assert any("Math drift" in m for m in retry_msgs)


def test_critical_prose_rules_footer_and_opt_verifier_clause_warnings() -> None:
    from agent.prompts import build_case_prompt
    from agent.tools import AgentDeps, simulate_allocation_and_test
    from data.db import build_case_bundle
    from pydantic_ai import RunContext
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    # 1. Anti-Lost-in-the-Middle CRITICAL_PROSE_RULES footer repeats active ad_limits.reason & measurement_definition
    bundle_03 = build_case_bundle("case_03")
    prompt_03 = build_case_prompt(bundle_03, {})
    assert "CRITICAL_PROSE_RULES (VERIFY BEFORE FINALIZING):" in prompt_03
    footer = prompt_03.split("CRITICAL_PROSE_RULES (VERIFY BEFORE FINALIZING):", 1)[1]
    for lim in bundle_03["active_ad_limits"]:
        if lim.get("reason"):
            assert lim["reason"] in footer

    # 2. Opt-Verifier clause check detects omitted indivisible block / shared cap / min outcomes without false positives
    bundle_synthetic = json.loads(json.dumps(bundle_03))
    bundle_synthetic["request"]["question"] = (
        "Shared meal table visual test. Share one combined spend cap across both ads, "
        "indivisible booking, and require at least 9 confirmed outcomes."
    )
    bundle_synthetic["active_ad_limits"] = [
        {
            "limit_id": "ad-limit_999",
            "scope_id": "scope_76",
            "ad_id": "ad_1",
            "reason": "Full block price only.",
            "reported_on": "2026-01-01",
            "effective_on": "2026-01-01",
        }
    ]
    plan_03 = json.dumps(_load_sample_plan("case_03"))
    deps = AgentDeps(case_id="case_03", bundle=bundle_synthetic)
    ctx = RunContext(deps=deps, model=TestModel(), usage=RunUsage())

    res_warn = simulate_allocation_and_test(ctx, draft_plan_json=plan_03, constraints_json=None)
    joined_w = "\n".join(res_warn["warnings"])
    assert "discrete_blocks" in joined_w
    assert "shared_caps" in joined_w
    assert "min_confirmed_outcomes" in joined_w

    # Providing those structured fields clears all 3 warnings
    full_constraints = json.dumps(
        {
            "case_id": "case_03",
            "discrete_blocks": [{"ad_id": "ad_1", "scope_id": "scope_1", "block_price_usd": 50}],
            "shared_caps": [{"ad_ids": ["ad_1", "ad_2"], "max_shared_spend_usd": 100.0}],
            "min_confirmed_outcomes": 9,
        }
    )
    res_clean = simulate_allocation_and_test(ctx, draft_plan_json=plan_03, constraints_json=full_constraints)
    assert res_clean["warnings"] == []

    # Unrelated "shared meal table" alone must not trigger shared_caps warning
    bundle_clean = json.loads(json.dumps(bundle_03))
    bundle_clean["request"]["question"] = "Pick placements showing a shared meal table."
    bundle_clean["active_ad_limits"] = []
    deps_clean = AgentDeps(case_id="case_03", bundle=bundle_clean)
    ctx_clean = RunContext(deps=deps_clean, model=TestModel(), usage=RunUsage())
    res_none = simulate_allocation_and_test(ctx_clean, draft_plan_json=plan_03, constraints_json=None)
    assert res_none["warnings"] == []


def test_allocator_alignment_and_dm_completeness_enforced_by_validator(tmp_path: Path) -> None:
    valid_24 = _load_sample_plan("case_24")
    # Valid-under-cap & budget-reconciled, but drifted from run_allocator_tool (33 instead of 84)
    drifted_24 = json.loads(json.dumps(valid_24))
    old_usd = drifted_24["allocations_json"][0]["allocation_usd"]
    drifted_24["allocations_json"][0]["allocation_usd"] = 33
    drifted_24["unallocated_budget_usd"] = old_usd - 33

    # Correct allocation, but omitted spend_usd / qualifying_outcomes on the funded placement
    null_dm_24 = json.loads(json.dumps(valid_24))
    funded_key = (
        valid_24["allocations_json"][0]["ad_variant_id"],
        valid_24["allocations_json"][0]["scope"]["scope_id"],
    )
    for dm in null_dm_24["decision_metrics_json"]:
        if (dm["ad_variant_id"], dm["scope"]["scope_id"]) == funded_key:
            dm["spend_usd"] = None
            dm["qualifying_outcomes"] = None

    step = {"i": 0}
    retries: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(valid_24)})]
            )
        if step["i"] == 3:
            return _output_text(drifted_24)
        if step["i"] == 4:
            retries.append(str(messages[-1]))
            return _output_text(null_dm_24)
        if step["i"] == 5:
            retries.append(str(messages[-1]))
            return _output_text(valid_24)
        return _output_text(valid_24)

    plan, trace = solve_case(
        "case_24",
        model=FunctionModel(fn),
        traces_dir=tmp_path / "traces",
        run_name="align_test",
    )
    assert plan.case_id == "case_24"
    assert any("Allocation mismatch vs last `run_allocator_tool`" in r for r in retries)
    assert any("omitted confirmed historical" in r for r in retries)


def test_leave_one_out_exemplar_and_selective_escalation(tmp_path: Path) -> None:
    from agent.exemplars import MAX_EXEMPLAR_CHARS, select_structural_exemplar
    from agent.prompts import MAX_PROMPT_CHARS, build_case_prompt
    from data.db import build_case_bundle

    # 1. Leave-one-out check across all 37 sample cases
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        sample_rows = list(csv.DictReader(f))
    for row in sample_rows:
        cid = row["case_id"]
        bundle = build_case_bundle(cid)
        ex = select_structural_exemplar(bundle)
        assert ex is not None
        assert len(ex) <= MAX_EXEMPLAR_CHARS
        assert row["question"][:60] not in ex
        prompt = build_case_prompt(bundle, {})
        assert len(prompt) <= MAX_PROMPT_CHARS
        assert "max_spend_usd - proposed allocation_usd" in prompt
        assert "verify its exact `scope_id` and `region`" in prompt

    # 2. Selective escalation on primary exhausted retries -> trace['escalated'] == True
    valid_03 = _load_sample_plan("case_03")

    def always_bad_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Never calls tools -> exhausts output retries (3)
        return _output_text(valid_03)

    esc_step = {"i": 0}

    def esc_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        esc_step["i"] += 1
        if esc_step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if esc_step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "run_cohort_and_test_math_tool",
                        {"operation": "max_tolerable", "denominator": 100, "operator": "<=", "limit_pct": 5.0},
                    )
                ]
            )
        if esc_step["i"] == 3:
            return ModelResponse(
                parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(valid_03)})]
            )
        return _output_text(valid_03)

    plan, trace = solve_case(
        "case_03",
        model=FunctionModel(always_bad_fn),
        escalation_model=FunctionModel(esc_fn),
        traces_dir=tmp_path / "traces",
        run_name="esc_test",
    )
    assert plan.case_id == "case_03"
    assert trace["escalated"] is True
    assert "exhausted_output_retries" in str(trace["escalation_reason"])


def test_net_value_per_ad_contributions_and_min_confirmed_outcomes_floor() -> None:
    from agent.prompts import build_case_prompt
    from agent.tools import AgentDeps, run_allocator_tool
    from data.db import build_case_bundle
    from pydantic_ai import RunContext
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    # 1. net_value case missing CSV outcome_value_usd (case_36 from scored set)
    b36 = build_case_bundle("case_36")
    prompt_36 = build_case_prompt(b36, {})
    assert "per_ad_contributions" in prompt_36

    deps_36 = AgentDeps(case_id="case_36", bundle=b36)
    ctx_36 = RunContext(deps=deps_36, model=TestModel(), usage=RunUsage())

    # Without constraints_json, returns structured guidance rather than crashing
    err_res = run_allocator_tool(ctx_36, constraints_json=None)
    assert err_res["valid"] is False
    assert "per_ad_contributions" in err_res["error"]

    # With dict-shorthand per_ad_contributions (even without case_id), computes net_value cleanly
    ok_res = run_allocator_tool(
        ctx_36,
        constraints_json='{"per_ad_contributions": {"ad_09": 22.0, "ad_11": 25.0}}',
    )
    assert "allocations" in ok_res
    assert len(ok_res["allocations"]) >= 1
    assert ok_res["decision_metrics_defaults"][0]["primary"]["name"] == "net_value"

    # Verify verify_plan_tier1 works cleanly with the ExtractedCaseConstraints built by run_allocator_tool
    from schemas.contracts import CampaignPlanRow, DecisionMetricItem

    plan_36 = CampaignPlanRow(
        case_id="case_36",
        allocations_json=ok_res["allocations"],
        unallocated_budget_usd=ok_res["unallocated_budget_usd"],
        decision_metrics_json=[DecisionMetricItem.model_validate(d) for d in ok_res["decision_metrics_defaults"]],
        rationale="Allocated using signed per-ad net contribution.",
    )
    assert verify_plan_tier1(plan_36, b36, deps_36.constraints) == []

    # 2. min_confirmed_outcomes floor (case_43: requires at least 9 confirmed outcomes)
    b43 = build_case_bundle("case_43")
    prompt_43 = build_case_prompt(b43, {})
    assert '{"min_confirmed_outcomes": 9}' in prompt_43

    deps_43 = AgentDeps(case_id="case_43", bundle=b43)
    ctx_43 = RunContext(deps=deps_43, model=TestModel(), usage=RunUsage())
    res_43 = run_allocator_tool(ctx_43, constraints_json='{"min_confirmed_outcomes": 9}')
    dm_map = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in res_43["decision_metrics_defaults"]}
    for a in res_43["allocations"]:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        assert dm_map[key]["qualifying_outcomes"] >= 9

    # Setting an ultra-high floor rejects previously funded allocations in verify_plan_tier1
    plan_43_bad = CampaignPlanRow(
        case_id="case_43",
        allocations_json=res_43["allocations"],
        unallocated_budget_usd=res_43["unallocated_budget_usd"],
        decision_metrics_json=[DecisionMetricItem.model_validate(d) for d in res_43["decision_metrics_defaults"]],
        rationale="Testing floor verification.",
    )
    from schemas.contracts import ExtractedCaseConstraints

    errs_floor = verify_plan_tier1(plan_43_bad, b43, ExtractedCaseConstraints(min_confirmed_outcomes=999))
    assert any("min_confirmed_outcomes=999" in e for e in errs_floor)


def test_runner_shard_partitioning_and_skips_shared_outputs(tmp_path: Path, capsys: Any) -> None:
    import pytest
    from config import parse_shard_spec, slice_for_shard

    for bad in ("0/4", "5/4", "bad", "1/0", "2"):
        with pytest.raises(ValueError):
            parse_shard_spec(bad)

    items_500 = [f"case_{i}" for i in range(1, 501)]
    for n in (4, 7):
        seen: list[str] = []
        for k in range(1, n + 1):
            chunk, (pk, pn) = slice_for_shard(items_500, f"{k}/{n}")
            assert (pk, pn) == (k, n)
            seen.extend(chunk)
        assert len(seen) == 500
        assert seen == items_500

    subset = ["case_01", "case_02", "case_04", "case_05", "case_26"]
    out_csv = tmp_path / "output.csv"
    usage_md = tmp_path / "usage_report.md"
    ckpt_dir = tmp_path / "checkpoints"
    trace_dir = tmp_path / "traces"

    drafts_by_cid: dict[str, dict[str, Any]] = {}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        import re

        m_cid = re.search(r"case_\d+", str(messages[0]))
        assert m_cid is not None
        cid = m_cid.group(0)
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if len(messages) == 3:
            raw = messages[-1].parts[0].content
            alloc_res = raw if isinstance(raw, dict) else json.loads(raw)
            draft = {
                "case_id": cid,
                "allocations_json": alloc_res["allocations"],
                "unallocated_budget_usd": alloc_res["unallocated_budget_usd"],
                "decision_metrics_json": alloc_res["decision_metrics_defaults"],
                "comparisons_json": [],
                "creative_recommendations_json": [],
                "evidence_refs_json": [{"source_id": cid, "detail": "Request brief."}],
                "rationale": "Allocated deterministically; remaining budget held where unsupported.",
            }
            drafts_by_cid[cid] = draft
            return ModelResponse(parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(draft)})])
        return ModelResponse(parts=[TextPart(json.dumps(drafts_by_cid[cid]))])

    capsys.readouterr()
    executed_ids_by_shard: list[list[str]] = []
    for k in range(1, 4):
        summary = run_batch(
            dataset="sample",
            case_ids=subset,
            run_name="shard_test",
            output_path=out_csv,
            usage_report_path=usage_md,
            checkpoints_dir=ckpt_dir,
            traces_dir=trace_dir,
            model=FunctionModel(fn),
            shard=f"{k}/3",
        )
        err = capsys.readouterr().err
        assert f"[shard {k}/3]" in err
        assert summary["shard"] == f"{k}/3"
        assert summary["output_csv"] is None
        assert not out_csv.exists()
        assert not usage_md.exists()
        chunk_ids, _ = slice_for_shard(subset, f"{k}/3")
        assert summary["total_cases"] == len(chunk_ids)
        assert summary["executed"] == len(chunk_ids)
        executed_ids_by_shard.append(chunk_ids)

    all_sharded = [cid for chunk in executed_ids_by_shard for cid in chunk]
    assert len(all_sharded) == len(subset)
    assert set(all_sharded) == set(subset)
    for cid in subset:
        assert (ckpt_dir / "shard_test" / f"{cid}.json").is_file()
        assert (trace_dir / "shard_test" / f"{cid}.json").is_file()

    # Final unsharded merge reads cached checkpoints without calling the model
    def fail_if_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Should load all sharded checkpoints from cache")

    merged = run_batch(
        dataset="sample",
        case_ids=subset,
        run_name="shard_test",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoints_dir=ckpt_dir,
        traces_dir=trace_dir,
        model=FunctionModel(fail_if_called),
    )
    assert merged["shard"] is None
    assert merged["executed"] == 0
    assert merged["skipped_from_checkpoint"] == len(subset)
    assert out_csv.is_file()
    assert usage_md.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == subset


def test_verify_plan_tier1_net_value_empty_csv_without_constraints(tmp_path: Path) -> None:
    from agent.runner import _load_valid_checkpoint, _save_checkpoint
    from agent.tools import AgentDeps, run_allocator_tool
    from pydantic_ai import RunContext
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage
    from schemas.contracts import DecisionMetricItem

    b36 = build_case_bundle("case_36")
    assert not b36["request"]["outcome_value_usd"]

    deps = AgentDeps(case_id="case_36", bundle=b36)
    ctx = RunContext(deps=deps, model=TestModel(), usage=RunUsage())
    res = run_allocator_tool(ctx, constraints_json='{"per_ad_contributions": {"ad_09": 22.0, "ad_11": 25.0}}')

    plan_36 = CampaignPlanRow(
        case_id="case_36",
        allocations_json=res["allocations"],
        unallocated_budget_usd=res["unallocated_budget_usd"],
        decision_metrics_json=[DecisionMetricItem.model_validate(d) for d in res["decision_metrics_defaults"]],
        rationale="Allocated with prose per-ad contributions.",
    )
    # Must validate cleanly with constraints=None (no NameError and no primary.status drift)
    assert verify_plan_tier1(plan_36, b36, constraints=None) == []

    # Checkpoint save + reload must treat it as valid CACHED
    ckpt_file = tmp_path / "case_36.json"
    _save_checkpoint(ckpt_file, plan_36, {"usage": {"requests": 3}, "model": "test"})
    loaded = _load_valid_checkpoint(ckpt_file, "case_36", DATASET_DIR)
    assert loaded is not None
    assert loaded[0].case_id == "case_36"

    # Real spend drift must still be caught even with constraints=None
    bad_plan = plan_36.model_copy(deep=True)
    bad_plan.decision_metrics_json[0].spend_usd = 9999.0
    errs = verify_plan_tier1(bad_plan, b36, constraints=None)
    assert any("spend_usd" in e for e in errs)


def test_opt_verifier_blocking_stress_math_and_primary_metric_invariant(tmp_path: Path) -> None:
    import pytest
    from pydantic import ValidationError
    from schemas.contracts import MetricStatus, PrimaryMetric

    # 1. PrimaryMetric invariant: pending / unavailable must have value=None, confirmed 0 stays numeric
    with pytest.raises(ValidationError, match="must have value=None"):
        PrimaryMetric(name="cpa", value=12.5, unit="USD", status=MetricStatus.pending)
    with pytest.raises(ValidationError, match="must have value=None"):
        PrimaryMetric(name="net_value", value=0, unit="USD", status=MetricStatus.unavailable)
    ok_zero = PrimaryMetric(name="net_value", value=0, unit="USD", status=MetricStatus.confirmed)
    assert ok_zero.value == 0
    ok_pend = PrimaryMetric(name="cpa", value=None, unit="USD", status=MetricStatus.pending)
    assert ok_pend.value is None

    # 2. Required test/stress math in @agent.output_validator: case_642 rejects if run_cohort_and_test_math_tool omitted
    from agent.tools import AgentDeps, run_allocator_tool
    from pydantic_ai import RunContext
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    b642 = build_case_bundle("case_642")
    res_642 = run_allocator_tool(RunContext(deps=AgentDeps(case_id="case_642", bundle=b642), model=TestModel(), usage=RunUsage()))
    draft_642 = {
        "case_id": "case_642",
        "allocations_json": res_642["allocations"],
        "unallocated_budget_usd": res_642["unallocated_budget_usd"],
        "decision_metrics_json": res_642["decision_metrics_defaults"],
        "comparisons_json": [],
        "creative_recommendations_json": [],
        "evidence_refs_json": [{"source_id": "case_642", "detail": "Request brief."}],
        "rationale": "Stress test worst-case 2% misroute rate.",
    }
    step_642 = {"i": 0}
    retries_642: list[str] = []

    def fn_642(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step_642["i"] += 1
        if step_642["i"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if step_642["i"] == 2:
            return ModelResponse(parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(draft_642)})])
        if step_642["i"] == 3:
            # Should be rejected because run_cohort_and_test_math_tool was not called
            return _output_text(draft_642)
        if step_642["i"] == 4:
            retries_642.append(str(messages[-1]))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "run_cohort_and_test_math_tool",
                        {"operation": "stress_test", "numerator": 0, "denominator": 100, "delta_numerator": 2, "operator": "<=", "limit_pct": 2.0},
                    )
                ]
            )
        return _output_text(draft_642)

    plan_642, _ = solve_case("case_642", model=FunctionModel(fn_642), traces_dir=tmp_path / "traces", run_name="stress_req")
    assert plan_642.case_id == "case_642"
    assert any("run_cohort_and_test_math_tool" in m for m in retries_642)

    # 3. Blocking Opt-Verifier warning in @agent.output_validator: case_43 omits min_confirmed_outcomes -> ModelRetry -> resolved -> PASS
    b43 = build_case_bundle("case_43")
    res_43_bad = run_allocator_tool(RunContext(deps=AgentDeps(case_id="case_43", bundle=b43), model=TestModel(), usage=RunUsage()))
    draft_43_bad = {
        "case_id": "case_43",
        "allocations_json": res_43_bad["allocations"],
        "unallocated_budget_usd": res_43_bad["unallocated_budget_usd"],
        "decision_metrics_json": res_43_bad["decision_metrics_defaults"],
        "comparisons_json": [],
        "creative_recommendations_json": [],
        "evidence_refs_json": [{"source_id": "case_43", "detail": "Request brief."}],
        "rationale": "Draft before constraint.",
    }
    res_43_good = run_allocator_tool(
        RunContext(deps=AgentDeps(case_id="case_43", bundle=b43), model=TestModel(), usage=RunUsage()),
        constraints_json='{"min_confirmed_outcomes": 9}',
    )
    draft_43_good = {
        "case_id": "case_43",
        "allocations_json": res_43_good["allocations"],
        "unallocated_budget_usd": res_43_good["unallocated_budget_usd"],
        "decision_metrics_json": res_43_good["decision_metrics_defaults"],
        "comparisons_json": [],
        "creative_recommendations_json": [],
        "evidence_refs_json": [{"source_id": "case_43", "detail": "Request brief."}],
        "rationale": "Applied min_confirmed_outcomes=9 floor.",
    }
    step_43 = {"i": 0}
    retries_43: list[str] = []

    def fn_43(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step_43["i"] += 1
        if step_43["i"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {})])
        if step_43["i"] == 2:
            return ModelResponse(parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(draft_43_bad)})])
        if step_43["i"] == 3:
            # Emitting with unresolved Opt-Verifier warning triggers ModelRetry
            return _output_text(draft_43_bad)
        if step_43["i"] == 4:
            retries_43.append(str(messages[-1]))
            return ModelResponse(parts=[ToolCallPart("run_allocator_tool", {"constraints_json": '{"min_confirmed_outcomes": 9}'})])
        if step_43["i"] == 5:
            return ModelResponse(parts=[ToolCallPart("simulate_allocation_and_test", {"draft_plan_json": json.dumps(draft_43_good)})])
        return _output_text(draft_43_good)

    plan_43, _ = solve_case("case_43", model=FunctionModel(fn_43), traces_dir=tmp_path / "traces", run_name="opt_block")
    assert plan_43.case_id == "case_43"
    assert any("Opt-Verifier detected omitted constraint clauses" in m for m in retries_43)
