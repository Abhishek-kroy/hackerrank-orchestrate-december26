"""Deterministic marketing metrics, cohort stress tests, pooling, and test feasibility math."""

from __future__ import annotations

import math
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Literal

from schemas.contracts import (
    MetricStatus,
    PrimaryMetric,
    SecondaryMetric,
    TestTermsSpec,
    round_metric_value,
)


def compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    status: MetricStatus = MetricStatus.confirmed,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> PrimaryMetric:
    """Compute primary metric deterministically from spend and qualifying outcomes."""
    if status != MetricStatus.confirmed or qualifying_outcomes is None:
        unit = "count" if objective == "max_confirmed_outcomes" else "USD"
        return PrimaryMetric(name=objective, value=None, unit=unit, status=status)

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            return PrimaryMetric(
                name="cost_per_outcome",
                value=None,
                unit="USD",
                status=MetricStatus.unavailable,
            )
        val = round_metric_value(spend_usd / qualifying_outcomes)
        return PrimaryMetric(name="cost_per_outcome", value=val, unit="USD", status=MetricStatus.confirmed)

    if objective == "max_confirmed_outcomes":
        return PrimaryMetric(
            name="max_confirmed_outcomes",
            value=int(qualifying_outcomes),
            unit="count",
            status=MetricStatus.confirmed,
        )

    if objective == "net_value":
        if outcome_value_usd is None:
            raise ValueError("net_value objective requires outcome_value_usd")
        inc = float(incentive_cost_usd or 0.0)
        val = round_metric_value(qualifying_outcomes * (float(outcome_value_usd) - inc) - float(spend_usd))
        return PrimaryMetric(name="net_value", value=val, unit="USD", status=MetricStatus.confirmed)

    raise ValueError(f"Unsupported objective '{objective}'")


def check_secondary_limit(value: float, operator: Literal["<=", ">="], limit: float) -> bool:
    """Evaluate secondary guardrail condition using rounded percentage."""
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported operator '{operator}'")


def compute_secondary_metric(
    *,
    name: str,
    numerator: int | None,
    denominator: int | None,
    operator: Literal["<=", ">="],
    limit_pct: float,
    status: MetricStatus = MetricStatus.confirmed,
    include_counts: bool = False,
) -> SecondaryMetric:
    """Compute secondary percentage metric and guardrail check deterministically."""
    if status in (MetricStatus.pending, MetricStatus.unavailable) or numerator is None or not denominator:
        eff_status = MetricStatus.pending if status == MetricStatus.pending else MetricStatus.unavailable
        return SecondaryMetric(
            name=name,
            value=None,
            unit="percent",
            status=eff_status,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=numerator if include_counts else None,
            denominator=denominator if include_counts else None,
        )

    pct = round((numerator / denominator) * 100.0, 2)
    meets = check_secondary_limit(pct, operator, float(limit_pct))
    return SecondaryMetric(
        name=name,
        value=pct,
        unit="percent",
        status=MetricStatus.confirmed,
        operator=operator,
        limit=limit_pct,
        meets_limit=meets,
        numerator=numerator if include_counts else None,
        denominator=denominator if include_counts else None,
    )


def stress_test_cohort(
    *,
    numerator: int,
    denominator: int,
    delta_numerator: int,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> dict[str, Any]:
    """Recalculate secondary rate and guardrail pass/fail after perturbing cohort numerator."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    new_num = numerator + delta_numerator
    if new_num < 0 or new_num > denominator:
        raise ValueError(f"Perturbed numerator {new_num} out of bounds [0, {denominator}]")
    orig_pct = round((numerator / denominator) * 100.0, 2)
    new_pct = round((new_num / denominator) * 100.0, 2)
    return {
        "original_numerator": numerator,
        "new_numerator": new_num,
        "denominator": denominator,
        "original_pct": orig_pct,
        "new_pct": new_pct,
        "original_meets_limit": check_secondary_limit(orig_pct, operator, limit_pct),
        "new_meets_limit": check_secondary_limit(new_pct, operator, limit_pct),
    }


def max_tolerable_events(
    *,
    denominator: int,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> int:
    """Compute max tolerable bad events (for <=) or min required successes (for >=) at given cohort size."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    exact = (Decimal(str(limit_pct)) * Decimal(denominator)) / Decimal(100)
    if operator == "<=":
        return int(math.floor(exact))
    if operator == ">=":
        return int(math.ceil(exact))
    raise ValueError(f"Unsupported operator '{operator}'")


def pool_deliveries(
    deliveries: list[dict[str, Any]],
    *,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: Literal["<=", ">="],
    secondary_limit_pct: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    eligible_only: bool = False,
) -> dict[str, Any]:
    """Pool multiple deliveries (e.g., multi-delivery A/B arm or cross-market total)."""
    if eligible_only:
        deliveries = [d for d in deliveries if (d.get("scope") or {}).get("eligible") == 1]
    total_spend = sum(float(d["spend_usd"]) for d in deliveries)
    total_outcomes = 0
    outcome_pending = False
    outcome_unavail = False

    total_num = 0
    total_den = 0
    sec_pending = False
    sec_unavail = False

    for d in deliveries:
        outs = [o for o in d.get("outcomes", []) if o["event"] == success_event]
        if not outs:
            outs = d.get("outcomes", [])
        if not outs:
            outcome_unavail = True
        else:
            o = outs[0]
            if o["status"] == "confirmed" and o["count"] is not None:
                total_outcomes += int(o["count"])
            elif o["status"] == "pending":
                outcome_pending = True
            else:
                outcome_unavail = True

        secs = [s for s in d.get("secondary_reports", []) if s["metric"] == secondary_metric]
        if not secs:
            secs = d.get("secondary_reports", [])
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

    p_status = (
        MetricStatus.pending
        if outcome_pending
        else (MetricStatus.unavailable if outcome_unavail else MetricStatus.confirmed)
    )
    s_status = (
        MetricStatus.pending
        if sec_pending
        else (MetricStatus.unavailable if sec_unavail or total_den == 0 else MetricStatus.confirmed)
    )

    primary = compute_primary_metric(
        objective=objective,
        spend_usd=total_spend,
        qualifying_outcomes=total_outcomes if p_status == MetricStatus.confirmed else None,
        status=p_status,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )
    secondary = compute_secondary_metric(
        name=secondary_metric,
        numerator=total_num if s_status == MetricStatus.confirmed else None,
        denominator=total_den if s_status == MetricStatus.confirmed else None,
        operator=secondary_operator,
        limit_pct=secondary_limit_pct,
        status=s_status,
        include_counts=True,
    )
    return {
        "delivery_ids": [d["delivery_id"] for d in deliveries],
        "spend_usd": round(total_spend, 2),
        "qualifying_outcomes": total_outcomes if p_status == MetricStatus.confirmed else None,
        "primary": primary,
        "secondary": secondary,
    }


def project_discrete_block(
    *,
    block_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
    per_unit_contribution_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Project whole outcomes (floored) and optional net value for a discrete block booking."""
    if historical_spend_usd <= 0:
        raise ValueError("historical_spend_usd must be positive")
    exact_outcomes = (
        Decimal(str(block_price_usd)) * Decimal(historical_outcomes) / Decimal(str(historical_spend_usd))
    )
    projected_outcomes = int(math.floor(exact_outcomes))
    result: dict[str, Any] = {
        "block_price_usd": block_price_usd,
        "projected_outcomes": projected_outcomes,
        "exact_projected_outcomes": float(round(exact_outcomes, 4)),
    }
    if per_unit_contribution_usd is not None:
        net_per_unit = Decimal(str(per_unit_contribution_usd)) - Decimal(str(incentive_cost_usd))
        total_contrib = Decimal(projected_outcomes) * net_per_unit
        net_val = float(round(total_contrib - Decimal(str(block_price_usd)), 2))
        result["net_value_usd"] = net_val
        result["positive_net_value"] = net_val > 0
    return result


def compute_test_feasibility(
    terms: TestTermsSpec,
    *,
    available_budget_usd: float,
) -> dict[str, Any]:
    """Evaluate cost, shortfall, delivery days, and deadline feasibility for a proposed A/B test."""
    est_cost = terms.total_estimated_cost_usd()
    fits_budget = float(available_budget_usd) >= est_cost
    shortfall = round(max(0.0, est_cost - float(available_budget_usd)), 2)

    delivery_days: int | None = None
    total_days: int | None = None
    result_date_str: str | None = None
    fits_deadline: bool | None = None

    if terms.recipients_per_arm and terms.daily_capacity_per_arm:
        delivery_days = math.ceil(terms.recipients_per_arm / terms.daily_capacity_per_arm)
        if terms.review_days is not None:
            total_days = delivery_days + terms.review_days
            if terms.slot_date:
                start_dt = date.fromisoformat(terms.slot_date)
                offset = total_days if terms.start_date_is_day_zero else max(0, total_days - 1)
                res_dt = start_dt + timedelta(days=offset)
                result_date_str = res_dt.isoformat()
                if terms.result_deadline:
                    fits_deadline = res_dt <= date.fromisoformat(terms.result_deadline)

    enough_recipients: bool | None = None
    if terms.recipients_per_arm is not None and terms.available_recipients_per_arm is not None:
        enough_recipients = terms.available_recipients_per_arm >= terms.recipients_per_arm

    return {
        "estimated_cost_usd": est_cost,
        "available_for_test_usd": round(float(available_budget_usd), 2),
        "fits_budget": fits_budget,
        "shortfall_usd": shortfall,
        "delivery_days": delivery_days,
        "total_days": total_days,
        "result_date": result_date_str,
        "fits_deadline": fits_deadline,
        "enough_recipients": enough_recipients,
    }
