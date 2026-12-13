"""Pydantic v2 output contracts and extracted case-constraint schemas."""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SOURCE_ID_PATTERN = re.compile(
    r"^(case|scope|delivery|ad|ad-limit|outcome-report|secondary-report|ab-test|video-segment)_[A-Za-z0-9_-]+$"
)

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def round_metric_value(val: float | int | None) -> float | int | None:
    """Round numeric metric values to 2 decimal places, preserving None and 0."""
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError("Metric value cannot be boolean.")
    if val == 0:
        return 0 if isinstance(val, int) else 0.0
    rounded = round(float(val), 2)
    return rounded


def format_unallocated_budget(val: float | int) -> str:
    """Serialize integer unallocated_budget_usd without trailing '.0'."""
    fval = round(float(val), 2)
    if fval.is_integer():
        return str(int(fval))
    return f"{fval:.2f}".rstrip("0").rstrip(".")


def compact_json(items: list[BaseModel] | list[dict[str, Any]]) -> str:
    """Serialize a JSON array compactly on a single line."""
    dumped = [
        item.model_dump(mode="json", exclude_none=False) if isinstance(item, BaseModel) else item
        for item in items
    ]
    return json.dumps(dumped, separators=(",", ":"), ensure_ascii=False)


class MetricStatus(str, Enum):
    confirmed = "confirmed"
    pending = "pending"
    unavailable = "unavailable"
    partial_window = "partial_window"
    projected = "projected"


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: int

    @field_validator("allocation_usd", mode="before")
    @classmethod
    def _coerce_whole_int_usd(cls, v: Any) -> int:
        if isinstance(v, bool):
            raise ValueError("allocation_usd cannot be bool")
        f = float(v)
        if f < 0:
            raise ValueError("allocation_usd cannot be negative")
        if not f.is_integer():
            raise ValueError(f"allocation_usd must be an integer USD amount, got {v}")
        return int(f)


class PrimaryMetric(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    projected_outcomes: int | float | None = None
    uncertainty_bounds: str | None = None

    @field_validator("value")
    @classmethod
    def _round_primary_val(cls, v: float | int | None) -> float | int | None:
        return round_metric_value(v)

    @model_validator(mode="after")
    def _check_status_and_value(self) -> "PrimaryMetric":
        if self.status in (MetricStatus.pending, MetricStatus.unavailable):
            if self.value is not None:
                raise ValueError(
                    f"PrimaryMetric with status={self.status.value} must have value=None, got {self.value}"
                )
        return self


class SecondaryMetric(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None

    @field_validator("value")
    @classmethod
    def _round_sec_val(cls, v: float | int | None) -> float | int | None:
        return round_metric_value(v)

    @model_validator(mode="after")
    def _check_status_and_meets_limit(self) -> "SecondaryMetric":
        if self.status in (MetricStatus.pending, MetricStatus.unavailable):
            if self.value is not None or self.meets_limit is not None:
                raise ValueError(
                    f"SecondaryMetric with status={self.status.value} must have value=None and meets_limit=None"
                )
        elif self.status == MetricStatus.confirmed:
            if self.value is None or self.meets_limit is None:
                raise ValueError("Confirmed SecondaryMetric must have numeric value and boolean meets_limit")
        return self


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None
    sample_size_per_arm: int | None = None
    timing_days: int | None = None

    @model_validator(mode="after")
    def _check_comparison_fields(self) -> "ComparisonItem":
        if self.status == "analyzed" and not self.comparison_id:
            raise ValueError("Analyzed comparison must include comparison_id")
        if self.status == "proposed" and self.comparison_id is not None:
            raise ValueError("Proposed comparison must have comparison_id=None")
        return self


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str

    @field_validator("source_id")
    @classmethod
    def _validate_source_id_prefix(cls, v: str) -> str:
        if not SOURCE_ID_PATTERN.match(v):
            raise ValueError(f"Invalid evidence source_id '{v}': must match known prefix pattern")
        return v


class CampaignPlanRow(BaseModel):
    """Canonical representation of one row in output.csv / sample_output.csv."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    @field_validator("unallocated_budget_usd")
    @classmethod
    def _non_negative_unalloc(cls, v: float | int) -> float | int:
        if float(v) < 0:
            raise ValueError(f"unallocated_budget_usd cannot be negative: {v}")
        return int(v) if float(v).is_integer() else round(float(v), 2)

    def validate_budget_reconciliation(self, budget_usd: float) -> None:
        allocated = sum(a.allocation_usd for a in self.allocations_json)
        total = round(allocated + float(self.unallocated_budget_usd), 2)
        if abs(total - round(float(budget_usd), 2)) > 0.01:
            raise ValueError(
                f"{self.case_id}: allocated ({allocated}) + unallocated ({self.unallocated_budget_usd}) != budget ({budget_usd})"
            )

    def to_csv_dict(self) -> dict[str, str]:
        return {
            "case_id": self.case_id,
            "allocations_json": compact_json(self.allocations_json),
            "unallocated_budget_usd": format_unallocated_budget(self.unallocated_budget_usd),
            "decision_metrics_json": compact_json(self.decision_metrics_json),
            "creative_recommendations_json": compact_json(self.creative_recommendations_json),
            "comparisons_json": compact_json(self.comparisons_json),
            "evidence_refs_json": compact_json(self.evidence_refs_json),
            "rationale": self.rationale,
        }

    @classmethod
    def from_csv_dict(cls, row: dict[str, str]) -> "CampaignPlanRow":
        raw_unalloc = float(row["unallocated_budget_usd"])
        unalloc: int | float = int(raw_unalloc) if raw_unalloc.is_integer() else raw_unalloc
        return cls(
            case_id=row["case_id"],
            allocations_json=[AllocationItem.model_validate(x) for x in json.loads(row["allocations_json"])],
            unallocated_budget_usd=unalloc,
            decision_metrics_json=[
                DecisionMetricItem.model_validate(x) for x in json.loads(row["decision_metrics_json"])
            ],
            creative_recommendations_json=[
                CreativeRecommendationItem.model_validate(x)
                for x in json.loads(row["creative_recommendations_json"])
            ],
            comparisons_json=[ComparisonItem.model_validate(x) for x in json.loads(row["comparisons_json"])],
            evidence_refs_json=[EvidenceRefItem.model_validate(x) for x in json.loads(row["evidence_refs_json"])],
            rationale=row["rationale"],
        )


# --- ExtractedCaseConstraints covering all 6 ad_limits.reason + question categories ---


class ScopedCapRule(BaseModel):
    scope_id: str | None = None
    ad_id: str | None = None
    max_spend_usd: float
    remaining_capacity: int | None = None
    source_id: str | None = None


class SharedCapRule(BaseModel):
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    max_shared_spend_usd: float
    effective_on: str | None = None
    note: str = ""
    source_id: str | None = None

    @model_validator(mode="after")
    def _validate_multi_entity_scope(self) -> "SharedCapRule":
        if len(set(self.ad_ids)) + len(set(self.scope_ids)) < 2:
            raise ValueError(
                "SharedCapRule must name at least 2 ad_ids or scope_ids; "
                "single-ad limits from ad_limits are already enforced automatically."
            )
        return self


class EligibilityStopRule(BaseModel):
    ad_id: str | None = None
    scope_id: str | None = None
    blocked: bool = True
    required_visual_cues: list[str] = Field(default_factory=list)
    required_copy_terms: list[str] = Field(default_factory=list)
    required_language: str | None = None
    reason: str
    source_id: str | None = None


class DiscreteBlockOption(BaseModel):
    ad_id: str
    scope_id: str
    block_price_usd: int
    indivisible: bool = True
    per_unit_contribution_usd: float | None = None
    incentive_cost_usd: float = 0.0
    source_id: str | None = None


class TestTermsSpec(BaseModel):
    __test__ = False

    test_scope_id: str | None = None
    slot_date: str | None = None
    media_floor_per_arm_usd: float = 0.0
    setup_fee_usd: float = 0.0
    num_arms: int = 2
    recipients_per_arm: int | None = None
    available_recipients_per_arm: int | None = None
    daily_capacity_per_arm: int | None = None
    delivery_days: int | None = None
    review_days: int | None = None
    start_date_is_day_zero: bool = True
    result_deadline: str | None = None
    clearance_effective_on: str | None = None
    source_id: str | None = None

    def total_estimated_cost_usd(self) -> float:
        return round(self.num_arms * self.media_floor_per_arm_usd + self.setup_fee_usd, 2)


class FutureClearanceRule(BaseModel):
    ad_id: str | None = None
    scope_id: str | None = None
    clearance_effective_on: str
    rollout_approved_now: bool = False
    max_spend_after_effective_usd: float | None = None
    note: str = ""
    source_id: str | None = None


class AdContributionRule(BaseModel):
    ad_id: str
    contribution_usd: float


class ExtractedCaseConstraints(BaseModel):
    """Structured representation of all operational constraints parsed from question + ad_limits.reason."""

    case_id: str = ""
    spend_caps: list[ScopedCapRule] = Field(default_factory=list)
    shared_caps: list[SharedCapRule] = Field(default_factory=list)
    eligibility_stops: list[EligibilityStopRule] = Field(default_factory=list)
    discrete_blocks: list[DiscreteBlockOption] = Field(default_factory=list)
    min_confirmed_outcomes: int | None = None
    per_ad_contributions: list[AdContributionRule] = Field(default_factory=list)
    test_terms: TestTermsSpec | None = None
    future_clearances: list[FutureClearanceRule] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)

    @field_validator("per_ad_contributions", mode="before")
    @classmethod
    def _coerce_per_ad_contributions(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return [{"ad_id": str(k), "contribution_usd": float(val)} for k, val in v.items()]
        return v

    def per_ad_contribution_map(self) -> dict[str, float]:
        return {item.ad_id: item.contribution_usd for item in self.per_ad_contributions}
