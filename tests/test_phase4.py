"""Phase 4 exit-gate tests: Gemini schemas, 37-sample Tier 1, 6-fault chaos injection, Tier 2 judge."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from google.genai import _transformers as genai_transformers
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer

from agent.orchestrator import _prepare_creative_summaries, build_campaign_agent
from agent.prompts import build_case_prompt
from config import DATASET_DIR
from data.db import build_case_bundle
from evaluation.main import cluster_failure_modes, run_evaluation
from evaluation.schemas import FailureMode, JudgeRubricVerdict, RubricCriterionScore
from evaluation.tier1 import _direct_sqlite_record_dates, compare_to_ground_truth, verify_case_tier1
from evaluation.tier2 import build_judge_agent, build_judge_prompt
from media.indexer import DEFAULT_INDEX_PATH, load_creative_index_cache
from schemas.contracts import CampaignPlanRow, EvidenceRefItem, ExtractedCaseConstraints


def _load_sample_plan(case_id: str) -> CampaignPlanRow:
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["case_id"] == case_id:
                return CampaignPlanRow.from_csv_dict(r)
    raise KeyError(case_id)


def _assert_no_empty_object_or_open_additional(schema_obj: Any, path: str = "root") -> None:
    if isinstance(schema_obj, dict):
        if schema_obj.get("type") == "object":
            props = schema_obj.get("properties")
            assert props and len(props) > 0, f"Empty OBJECT properties at {path}"
        if "additionalProperties" in schema_obj:
            assert schema_obj["additionalProperties"] is False, f"Non-false additionalProperties at {path}"
        for k, v in schema_obj.items():
            _assert_no_empty_object_or_open_additional(v, f"{path}.{k}")
    elif isinstance(schema_obj, list):
        for idx, item in enumerate(schema_obj):
            _assert_no_empty_object_or_open_additional(item, f"{path}[{idx}]")


def test_all_gemini_tool_and_output_schemas_pass_t_schema() -> None:
    agent = build_campaign_agent(model=TestModel())
    judge = build_judge_agent(model=TestModel())
    assert agent._output_schema.mode == "prompted"
    assert judge._output_schema.mode == "prompted"

    forbidden_fsm_keywords = (
        "$defs",
        "pattern",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "format",
        "exclusiveMinimum",
        "exclusiveMaximum",
    )
    for name, tool in agent._function_toolset.tools.items():
        tr = GoogleJsonSchemaTransformer(tool.tool_def.parameters_json_schema).walk()
        gschema = genai_transformers.t_schema(None, tr)
        assert gschema is not None, f"{name} returned None from t_schema"
        _assert_no_empty_object_or_open_additional(tr, path=name)
        raw = json.dumps(tr)
        for kw in forbidden_fsm_keywords:
            assert kw not in raw, f"Tool {name} contains FSM keyword {kw}"

    for cls in (CampaignPlanRow, ExtractedCaseConstraints, JudgeRubricVerdict):
        tr = GoogleJsonSchemaTransformer(cls.model_json_schema()).walk()
        gschema = genai_transformers.t_schema(None, tr)
        assert gschema is not None
        _assert_no_empty_object_or_open_additional(tr, path=cls.__name__)
        raw = json.dumps(tr)
        for kw in ("pattern", "minimum", "maximum", "minLength", "maxLength", "format", "exclusiveMinimum", "exclusiveMaximum"):
            assert kw not in raw, f"Model {cls.__name__} contains FSM keyword {kw}"

    # Verify prompt payload optimization retains 100% of bundle IDs and stays compact
    bundle_01 = build_case_bundle("case_01")
    cache = load_creative_index_cache(DEFAULT_INDEX_PATH)
    prompt_01 = build_case_prompt(bundle_01, _prepare_creative_summaries(bundle_01, cache))
    assert len(prompt_01) < 25000
    for lim in bundle_01["active_ad_limits"] + bundle_01["scheduled_future_limits"]:
        assert lim["limit_id"] in prompt_01
        assert lim["reason"] in prompt_01
    for d in bundle_01["deliveries"]:
        assert d["delivery_id"] in prompt_01

    p01 = _load_sample_plan("case_01")
    t1_01 = verify_case_tier1(p01)
    judge_prompt_01 = build_judge_prompt(plan=p01, bundle=bundle_01, tier1=t1_01, creative_cache=cache)
    assert len(judge_prompt_01) < 20000  # Well below Groq 8K TPM ceiling


def test_tier1_passes_100pct_on_37_sample_outputs(tmp_path: Path) -> None:
    out_md = tmp_path / "evaluation.md"
    summary = run_evaluation(
        input_csv=DATASET_DIR / "sample_output.csv",
        dataset_label="sample",
        run_tier2=False,
        compare_gt_csv=DATASET_DIR / "sample_output.csv",
        output_md=out_md,
    )
    assert summary["total_cases"] == 37
    assert summary["tier1_passed"] == 37
    assert summary["passed"] == 37
    assert summary["failure_clusters"] == {}
    text = out_md.read_text(encoding="utf-8")
    assert "**Tier 1 Deterministic Pass:** 37 / 37 (100.0%)" in text
    assert "**Exact Allocation Match:** 37 / 37 (100.0%)" in text


def test_chaos_fault_injection_catches_all_6_faults() -> None:
    sqlite_meta = _direct_sqlite_record_dates(DATASET_DIR)

    # Fault 1: reported_on > as_of citation (secondary-report_05 reported 2026-06-08 > case_01 as_of 2026-06-05)
    p1 = _load_sample_plan("case_01")
    p1.evidence_refs_json.append(EvidenceRefItem(source_id="secondary-report_05", detail="Future leaked report"))
    r1 = verify_case_tier1(p1, sqlite_meta=sqlite_meta)
    assert not r1.passed
    assert FailureMode.cutoff_violation in r1.failure_modes

    # Fault 2: future effective_on > as_of cap used (case_62 active ad-limit_138=$0 vs future ad-limit_139=$125 effective 2026-10-11)
    bundle_62 = build_case_bundle("case_62")
    s62 = bundle_62["eligible_scopes"][0]["scope_id"]
    p2 = CampaignPlanRow(
        case_id="case_62",
        allocations_json=[{"ad_variant_id": "ad_135", "scope": {"scope_id": s62}, "allocation_usd": 125}],
        unallocated_budget_usd=0,
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[{"source_id": "ad-limit_139", "detail": "Used future limit"}],
        rationale="Used future cap.",
    )
    r2 = verify_case_tier1(p2, sqlite_meta=sqlite_meta)
    assert not r2.passed
    assert FailureMode.future_limit_used in r2.failure_modes
    assert FailureMode.cap_violation in r2.failure_modes

    # Fault 3: over-cap allocation (case_01 ad_12 capped at $55, allocate $70 and adjust unallocated)
    p3 = _load_sample_plan("case_01")
    p3.allocations_json[0].allocation_usd = 70
    p3.unallocated_budget_usd = 0
    r3 = verify_case_tier1(p3, sqlite_meta=sqlite_meta)
    assert not r3.passed
    assert FailureMode.cap_violation in r3.failure_modes

    # Fault 4a: ineligible scope allocation (case_02 ineligible scope)
    bundle_02 = build_case_bundle("case_02")
    inelig_sid = bundle_02["ineligible_scopes"][0]["scope_id"]
    p4a = _load_sample_plan("case_02")
    p4a.allocations_json[0].scope.scope_id = inelig_sid
    r4a = verify_case_tier1(p4a, sqlite_meta=sqlite_meta)
    assert not r4a.passed
    assert FailureMode.eligibility_violation in r4a.failure_modes

    # Fault 4b: peer ad allocated (case_33 allocates peer ad_91)
    p4b = _load_sample_plan("case_33")
    p4b.allocations_json[0].ad_variant_id = "ad_91"
    r4b = verify_case_tier1(p4b, sqlite_meta=sqlite_meta)
    assert not r4b.passed
    assert FailureMode.peer_allocated in r4b.failure_modes

    # Fault 5: wrong secondary rate math (case_01 ad_12 secondary altered from 4.0 to 15.0)
    p5 = _load_sample_plan("case_01")
    for dm in p5.decision_metrics_json:
        if dm.ad_variant_id == "ad_12" and dm.scope.scope_id == "scope_110":
            dm.secondary.value = 15.0
    r5 = verify_case_tier1(p5, sqlite_meta=sqlite_meta)
    assert not r5.passed
    assert FailureMode.math_drift in r5.failure_modes

    # Fault 6: fabricated evidence_refs_json ID not in DB/trace
    p6 = _load_sample_plan("case_01")
    p6.evidence_refs_json.append(EvidenceRefItem(source_id="ad-limit_999999", detail="Fabricated"))
    r6 = verify_case_tier1(p6, sqlite_meta=sqlite_meta)
    assert not r6.passed
    assert FailureMode.fabricated_citation in r6.failure_modes

    # Trajectory check even on zero-allocation case (case_13 with tools=[]): flags missing_trajectory_tool
    r7 = verify_case_tier1(
        _load_sample_plan("case_13"),
        trace={"tool_trace": [], "messages": [], "repair_rounds": 0},
        sqlite_meta=sqlite_meta,
    )
    assert not r7.passed
    assert FailureMode.missing_trajectory_tool in r7.failure_modes

    # Fault 8: decision_metrics_json spend_usd overwritten with new allocation (case_637: 80 -> 120)
    p8 = _load_sample_plan("case_637")
    p8.decision_metrics_json[0].spend_usd = 120.0
    r8 = verify_case_tier1(p8, sqlite_meta=sqlite_meta)
    assert not r8.passed
    assert FailureMode.math_drift in r8.failure_modes

    # Fault 9: synthetic creative_recommendations source_id ('media_1') rejected
    p9 = _load_sample_plan("case_01")
    p9.creative_recommendations_json[0].source_id = "media_1"
    r9 = verify_case_tier1(p9, sqlite_meta=sqlite_meta)
    assert not r9.passed
    assert FailureMode.fabricated_citation in r9.failure_modes


def test_tier2_judge_prompt_completeness_and_conditional_na_rubric(tmp_path: Path) -> None:
    from evaluation.tier2 import build_judge_prompt
    from media.indexer import load_creative_index_cache

    cc = load_creative_index_cache()
    # 1. Verify judge prompt includes eligible_scopes, ineligible_scopes, ads, campaign_brief, and outcome_value_usd
    for cid, expected_tokens in [
        ("case_03", ['"scope_76"', '"max_spend_usd":73.0', '"scope_115"']),
        ("case_13", ['"eligible_scopes"', '"ineligible_scopes"', '"Facebook"', '"Instagram"']),
        ("case_27", ['"outcome_value_usd":"42.0"', '"scope_26"', '"scope_07"']),
        ("case_32", ['"testing_allowance_text":"Up to USD 240']),
    ]:
        plan = _load_sample_plan(cid)
        bundle = build_case_bundle(cid)
        t1 = verify_case_tier1(plan)
        jp = build_judge_prompt(plan=plan, bundle=bundle, tier1=t1, creative_cache=cc)
        for tok in expected_tokens:
            assert tok in jp, f"{cid} judge prompt missing {tok}"

    # 2. Verify conditional N/A normalization on JudgeRubricVerdict
    verdict_na = JudgeRubricVerdict(
        case_id="case_06",
        overall_passed=False,  # must reconcile to True when N/A criteria are excluded!
        evidence_grounding=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Grounded."),
        ab_and_peer_reasoning=RubricCriterionScore(applicable=False, passed=False, score=5, justification="N/A"),
        decision_and_abstention_quality=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Optimal."),
        creative_actionability=RubricCriterionScore(applicable=False, passed=False, score=5, justification="N/A"),
        failure_modes=[FailureMode.ab_confounding_miss, FailureMode.creative_ungrounded],
        summary_verdict="Valid renewal plan.",
    )
    assert verdict_na.ab_and_peer_reasoning.passed is True
    assert verdict_na.creative_actionability.passed is True
    assert verdict_na.overall_passed is True
    assert verdict_na.failure_modes == []

    # 3. Offline blind calibration run across all 37 sample_output.csv rows (20 tuning + 17 held-out)
    def blind_judge_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_part = next(p for p in messages[0].parts if getattr(p, "part_kind", None) == "user-prompt")
        prompt = str(user_part.content)
        m = json.loads(prompt.split("AUDIT_PAYLOAD_JSON:\n", 1)[1])
        cid = m["case_id"]
        has_ab_or_peer = bool(m.get("ab_tests")) or bool(m.get("peer_evidence"))
        has_creative = bool(m["candidate_plan"].get("creative_recommendations_json"))
        v = JudgeRubricVerdict(
            case_id=cid,
            overall_passed=True,
            evidence_grounding=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Complete bundle verified."),
            ab_and_peer_reasoning=RubricCriterionScore(
                applicable=has_ab_or_peer, passed=True, score=5, justification="Checked." if has_ab_or_peer else "N/A"
            ),
            decision_and_abstention_quality=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Cap & guardrail valid."),
            creative_actionability=RubricCriterionScore(
                applicable=has_creative, passed=True, score=5, justification="Specific." if has_creative else "N/A"
            ),
            failure_modes=[],
            summary_verdict="Pass.",
        )
        return ModelResponse(parts=[TextPart(v.model_dump_json())])

    cal_md = tmp_path / "blind_cal.md"
    cal_summary = run_evaluation(
        input_csv=DATASET_DIR / "sample_output.csv",
        dataset_label="sample_blind_cal",
        run_tier2=True,
        compare_gt_csv=DATASET_DIR / "sample_output.csv",
        output_md=cal_md,
        checkpoints_dir=tmp_path / "ckpts",
        judge_model=FunctionModel(blind_judge_fn),
    )
    assert cal_summary["total_cases"] == 37
    assert cal_summary["passed"] == 37
    assert cal_summary["tier2_passed"] == 37


def test_tier2_judge_clustering_gt_diff_and_report_generation(tmp_path: Path) -> None:
    # Build a 2-row CSV: case_01 valid + case_26 slightly off GT budget
    p01 = _load_sample_plan("case_01")
    p26 = _load_sample_plan("case_26")
    p26_mod = p26.model_copy(deep=True)
    # Remove one valid allocation so budget still reconciles (valid Tier 1) but differs from GT
    removed = p26_mod.allocations_json.pop()
    p26_mod.unallocated_budget_usd = float(p26_mod.unallocated_budget_usd) + removed.allocation_usd

    in_csv = tmp_path / "pred.csv"
    with in_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(p01.to_csv_dict().keys()), lineterminator="\n")
        w.writeheader()
        w.writerow(p01.to_csv_dict())
        w.writerow(p26_mod.to_csv_dict())

    traces_dir = tmp_path / "traces"
    run_dir = traces_dir / "cal"
    run_dir.mkdir(parents=True)
    for cid in ("case_01", "case_26"):
        (run_dir / f"{cid}.json").write_text(
            json.dumps(
                {
                    "tool_trace": [{"tool": "run_allocator_tool"}, {"tool": "simulate_allocation_and_test"}],
                    "messages": [],
                    "repair_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

    def judge_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(messages[0])
        cid = "case_01" if '"case_id":"case_01"' in prompt else "case_26"
        passed = cid == "case_01"
        verdict = JudgeRubricVerdict(
            case_id=cid,
            overall_passed=passed,
            evidence_grounding=RubricCriterionScore(passed=True, score=5, justification="Grounded in bundle."),
            ab_and_peer_reasoning=RubricCriterionScore(passed=True, score=5, justification="Accurate isolation."),
            decision_and_abstention_quality=RubricCriterionScore(
                passed=passed,
                score=5 if passed else 2,
                justification="Optimal" if passed else "Left $50 unallocated unnecessarily.",
            ),
            creative_actionability=RubricCriterionScore(passed=True, score=4, justification="Clear timestamp."),
            failure_modes=[] if passed else [FailureMode.abstention_or_test_error],
            summary_verdict="All criteria passed." if passed else "Missed eligible reallocation.",
        )
        return ModelResponse(parts=[TextPart(verdict.model_dump_json())])

    out_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "eval_usage_report.md"
    summary = run_evaluation(
        input_csv=in_csv,
        dataset_label="sample",
        traces_dir=traces_dir,
        run_name="cal",
        run_tier2=True,
        compare_gt_csv=DATASET_DIR / "sample_output.csv",
        output_md=out_md,
        usage_report_md=usage_md,
        checkpoints_dir=tmp_path / "checkpoints",
        judge_model=FunctionModel(judge_fn),
    )
    assert summary["total_cases"] == 2
    assert summary["tier1_passed"] == 2
    assert summary["tier2_passed"] == 1
    assert summary["passed"] == 1
    assert summary["failure_clusters"] == {
        "budget_delta_vs_gt": 1,
        "abstention_or_test_error": 1,
    }
    md_text = out_md.read_text(encoding="utf-8")
    assert "## Failure-Mode Clustering" in md_text
    assert "| case_01 | **PASS**" in md_text
    assert "| case_26 | **FAIL**" in md_text
    assert usage_md.is_file()


def test_all_37_sample_prompts_strictly_capped_with_full_id_preservation() -> None:
    from agent.orchestrator import _prepare_creative_summaries
    from agent.prompts import MAX_PROMPT_CHARS, build_case_prompt
    from evaluation.tier2 import build_judge_prompt
    from media.indexer import DEFAULT_INDEX_PATH, load_creative_index_cache

    cc = load_creative_index_cache(DEFAULT_INDEX_PATH)
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37

    for row in rows:
        plan = CampaignPlanRow.from_csv_dict(row)
        bundle = build_case_bundle(plan.case_id)
        t1 = verify_case_tier1(plan)
        cp = build_case_prompt(bundle, _prepare_creative_summaries(bundle, cc))
        jp = build_judge_prompt(plan=plan, bundle=bundle, tier1=t1, creative_cache=cc)
        assert len(cp) <= MAX_PROMPT_CHARS, f"{plan.case_id} case_prompt={len(cp)}"
        assert len(jp) <= MAX_PROMPT_CHARS, f"{plan.case_id} judge_prompt={len(jp)}"
        for lim in bundle["active_ad_limits"] + bundle["scheduled_future_limits"]:
            assert lim["limit_id"] in cp and lim["limit_id"] in jp
            if lim.get("reason"):
                assert lim["reason"] in cp and lim["reason"] in jp
        for d in bundle["deliveries"]:
            assert d["delivery_id"] in cp and d["delivery_id"] in jp


def test_agentltl_warnings_and_sane_anomaly_triage_queue() -> None:
    from evaluation.main import render_evaluation_md
    from evaluation.schemas import CaseEvaluationVerdict

    # 1. AgentLTL ordering/coverage + unresolved Opt-Verifier warnings + escalated flag
    p32 = _load_sample_plan("case_32")  # has ab_tests
    bad_order_trace = {
        "escalated": True,
        "repair_rounds": 1,
        "tool_trace": [
            {"tool": "simulate_allocation_and_test", "args": {}, "result": {"valid": True, "errors": [], "warnings": ["Omitted min_confirmed_outcomes"]}},
            {"tool": "run_allocator_tool", "args": {}, "result": {"allocations": []}},
        ],
        "messages": [],
    }
    t1_32 = verify_case_tier1(p32, trace=bad_order_trace)
    assert t1_32.passed is True
    assert t1_32.escalated is True
    assert t1_32.repair_rounds == 1
    assert any("AgentLTL ordering" in w for w in t1_32.agentltl_warnings)
    assert any("run_cohort_and_test_math_tool" in w for w in t1_32.agentltl_warnings)
    assert t1_32.unresolved_opt_verifier_warnings == ["Omitted min_confirmed_outcomes"]

    # Also check peer coverage warning on case_33 (has peer_evidence and asks about peer benchmark)
    p33 = _load_sample_plan("case_33")
    no_peer_tool_trace = {
        "tool_trace": [
            {"tool": "run_allocator_tool", "args": {}, "result": {"allocations": []}},
            {"tool": "simulate_allocation_and_test", "args": {}, "result": {"valid": True, "errors": [], "warnings": []}},
        ],
        "messages": [],
    }
    t1_33 = verify_case_tier1(p33, trace=no_peer_tool_trace)
    assert any("get_peer_evidence_tool" in w for w in t1_33.agentltl_warnings)

    # 2. Verify fabricated delivery/scope/ad/ad-limit IDs in evidence_refs_json are caught cleanly
    p32_bad_ref = p32.model_copy(deep=True)
    p32_bad_ref.evidence_refs_json.append(
        p32_bad_ref.evidence_refs_json[0].model_copy(update={"source_id": "delivery_999999"})
    )
    t1_bad_ref = verify_case_tier1(p32_bad_ref, trace=no_peer_tool_trace)
    assert t1_bad_ref.passed is False
    assert any("delivery_999999" in e for e in t1_bad_ref.errors)

    # 3. Verify SANE & AbstentionBench Anomaly Triage Queue renders triggered rows
    t1_unalloc = t1_33.model_copy(update={"unallocated_all": True, "agentltl_warnings": []})
    verdicts = [
        CaseEvaluationVerdict(
            case_id="case_32",
            verdict="PASS",
            tier1=t1_32,
            summary_reason="Escalated and repaired cleanly.",
        ),
        CaseEvaluationVerdict(
            case_id="case_33",
            verdict="PASS",
            tier1=t1_unalloc,
            summary_reason="100% abstention.",
        ),
    ]
    md = render_evaluation_md(verdicts, dataset_label="scored", tier2_enabled=False)
    assert "## Anomaly Triage Queue" in md
    assert "escalated" in md
    assert "agentltl_warnings=2" in md
    assert "opt_verifier_warnings=1" in md
    assert "repair_rounds=1" in md
    assert "unallocated_all_budget" in md


def test_evaluator_shard_partitioning_and_skips_shared_reports(tmp_path: Path, capsys: Any) -> None:
    def blind_judge_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_part = next(p for p in messages[0].parts if getattr(p, "part_kind", None) == "user-prompt")
        m = json.loads(str(user_part.content).split("AUDIT_PAYLOAD_JSON:\n", 1)[1])
        cid = m["case_id"]
        v = JudgeRubricVerdict(
            case_id=cid,
            overall_passed=True,
            evidence_grounding=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Verified."),
            ab_and_peer_reasoning=RubricCriterionScore(applicable=False, passed=True, score=5, justification="N/A"),
            decision_and_abstention_quality=RubricCriterionScore(applicable=True, passed=True, score=5, justification="Valid."),
            creative_actionability=RubricCriterionScore(applicable=False, passed=True, score=5, justification="N/A"),
            failure_modes=[],
            summary_verdict="Pass.",
        )
        return ModelResponse(parts=[TextPart(v.model_dump_json())])

    out_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "eval_usage_report.md"
    ckpt_dir = tmp_path / "tier2_ckpts"
    capsys.readouterr()

    seen_counts = 0
    for k in range(1, 5):
        summary = run_evaluation(
            input_csv=DATASET_DIR / "sample_output.csv",
            dataset_label="sample_shard_eval",
            run_tier2=True,
            output_md=out_md,
            usage_report_md=usage_md,
            checkpoints_dir=ckpt_dir,
            judge_model=FunctionModel(blind_judge_fn),
            shard=f"{k}/4",
        )
        err = capsys.readouterr().err
        assert f"[shard {k}/4]" in err
        assert summary["shard"] == f"{k}/4"
        assert summary["evaluation_md"] is None
        assert not out_md.exists()
        assert not usage_md.exists()
        seen_counts += summary["total_cases"]

    assert seen_counts == 37
    cached_files = sorted(p.stem for p in (ckpt_dir / "eval_sample_shard_eval").glob("*.json"))
    assert len(cached_files) == 37

    # Final unsharded run combines all 37 cached Tier 2 verdicts with zero new judge calls
    def fail_if_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Should load all Tier 2 verdicts from shard cache")

    merged = run_evaluation(
        input_csv=DATASET_DIR / "sample_output.csv",
        dataset_label="sample_shard_eval",
        run_tier2=True,
        output_md=out_md,
        usage_report_md=usage_md,
        checkpoints_dir=ckpt_dir,
        judge_model=FunctionModel(fail_if_called),
    )
    assert merged["shard"] is None
    assert merged["total_cases"] == 37
    assert merged["tier2_passed"] == 37
    assert out_md.is_file()
    assert usage_md.is_file()
