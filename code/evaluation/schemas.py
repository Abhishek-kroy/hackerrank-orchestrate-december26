"""Pydantic v2 schemas for the Phase 4 Two-Tier Evaluator."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class FailureMode(str, Enum):
    cutoff_violation = "cutoff_violation"
    future_limit_used = "future_limit_used"
    cap_violation = "cap_violation"
    eligibility_violation = "eligibility_violation"
    peer_allocated = "peer_allocated"
    budget_mismatch = "budget_mismatch"
    guardrail_violation = "guardrail_violation"
    math_drift = "math_drift"
    schema_error = "schema_error"
    fabricated_citation = "fabricated_citation"
    missing_trajectory_tool = "missing_trajectory_tool"
    ab_confounding_miss = "ab_confounding_miss"
    creative_ungrounded = "creative_ungrounded"
    abstention_or_test_error = "abstention_or_test_error"
    budget_delta_vs_gt = "budget_delta_vs_gt"


class Tier1CaseResult(BaseModel):
    case_id: str
    passed: bool
    decision_passed: bool
    evidence_passed: bool
    math_passed: bool
    repair_rounds: int = 0
    model_retries: int = 0
    escalated: bool = False
    unallocated_all: bool = False
    tools_called: list[str] = Field(default_factory=list)
    failure_modes: list[FailureMode] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    agentltl_warnings: list[str] = Field(default_factory=list)
    unresolved_opt_verifier_warnings: list[str] = Field(default_factory=list)


class GroundTruthDiff(BaseModel):
    case_id: str
    exact_allocation_match: bool
    l1_budget_delta_usd: float
    unallocated_match: bool
    guardrail_agreement: bool
    creative_presence_match: bool
    comparison_status_match: bool


class RubricCriterionScore(BaseModel):
    applicable: bool = True
    passed: bool
    score: int = Field(..., description="Integer score from 1 to 5 (5 when applicable=False)")
    justification: str

    @field_validator("score")
    @classmethod
    def _validate_score_bounds(cls, v: int) -> int:
        if v < 1 or v > 5:
            raise ValueError("Score must be between 1 and 5")
        return v

    @model_validator(mode="after")
    def _normalize_not_applicable(self) -> "RubricCriterionScore":
        if not self.applicable:
            self.passed = True
        return self


class JudgeRubricVerdict(BaseModel):
    """Typed LLM-as-a-Judge verdict covering Evidence, Reasoning, and Abstention."""

    case_id: str
    overall_passed: bool
    evidence_grounding: RubricCriterionScore
    ab_and_peer_reasoning: RubricCriterionScore
    decision_and_abstention_quality: RubricCriterionScore
    creative_actionability: RubricCriterionScore
    failure_modes: list[FailureMode] = Field(default_factory=list)
    summary_verdict: str

    @model_validator(mode="after")
    def _reconcile_overall_pass_and_modes(self) -> "JudgeRubricVerdict":
        applicable_criteria = [
            c
            for c in (
                self.evidence_grounding,
                self.ab_and_peer_reasoning,
                self.decision_and_abstention_quality,
                self.creative_actionability,
            )
            if c.applicable
        ]
        self.overall_passed = all(c.passed for c in applicable_criteria)
        if self.overall_passed:
            self.failure_modes = []
        else:
            # Drop N/A failure modes if their corresponding dimension was not applicable
            if not self.ab_and_peer_reasoning.applicable:
                self.failure_modes = [m for m in self.failure_modes if m != FailureMode.ab_confounding_miss]
            if not self.creative_actionability.applicable:
                self.failure_modes = [m for m in self.failure_modes if m != FailureMode.creative_ungrounded]
        return self


class CaseEvaluationVerdict(BaseModel):
    case_id: str
    verdict: Literal["PASS", "FAIL"]
    tier1: Tier1CaseResult
    tier2: JudgeRubricVerdict | None = None
    gt_diff: GroundTruthDiff | None = None
    combined_failure_modes: list[FailureMode] = Field(default_factory=list)
    summary_reason: str
