"""Leave-one-out dynamic structural few-shot exemplar retrieval over sample_output.csv."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from data.db import build_case_bundle
from math_engine.allocator import allocate_budget, build_candidates_from_bundle

MAX_EXEMPLAR_CHARS = 1200


@dataclass(frozen=True)
class StructuralSignature:
    objective: str
    has_ad_limits: bool
    has_pending_reports: bool
    has_ab_test: bool
    has_unallocated: bool


@dataclass(frozen=True)
class ExemplarEntry:
    case_id: str
    signature: StructuralSignature
    rendered: str


def _bundle_has_pending(bundle: dict[str, Any]) -> bool:
    for d in bundle.get("deliveries", []):
        for rep in d.get("outcomes", []) + d.get("secondary_reports", []):
            if rep.get("status") == "pending":
                return True
    return False


def _trunc(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."


def _format_exemplar_block(
    *,
    sig: StructuralSignature,
    req_row: dict[str, str],
    out_row: dict[str, str],
) -> str:
    allocs = json.loads(out_row["allocations_json"])
    dms = json.loads(out_row["decision_metrics_json"])
    comps = json.loads(out_row["comparisons_json"])
    cre_recs = json.loads(out_row["creative_recommendations_json"])
    refs = json.loads(out_row["evidence_refs_json"])

    dm_sample = []
    for d in dms[:2]:
        dm_sample.append(
            {
                "ad": d.get("ad_variant_id"),
                "scope": (d.get("scope") or {}).get("scope_id"),
                "spend": d.get("spend_usd"),
                "outcomes": d.get("qualifying_outcomes"),
                "pri": (d.get("primary") or {}).get("value"),
                "sec_status": (d.get("secondary") or {}).get("status"),
                "sec_ok": (d.get("secondary") or {}).get("meets_limit"),
            }
        )
    ref_prefixes = sorted({str(r.get("source_id", "")).split("_", 1)[0] for r in refs if r.get("source_id")})
    comp_statuses = [c.get("status") for c in comps]

    snippet = {
        "signature": {
            "objective": sig.objective,
            "budget_usd": req_row.get("budget_usd"),
            "has_ad_limits": sig.has_ad_limits,
            "has_pending": sig.has_pending_reports,
            "has_ab_test": sig.has_ab_test,
            "has_unallocated": sig.has_unallocated,
        },
        "question_excerpt": _trunc(req_row.get("question", ""), 160),
        "output_pattern": {
            "allocations_json": [
                {"ad": a.get("ad_variant_id"), "scope": (a.get("scope") or {}).get("scope_id"), "usd": a.get("allocation_usd")}
                for a in allocs[:4]
            ],
            "unallocated_budget_usd": out_row.get("unallocated_budget_usd"),
            "decision_metrics_sample": dm_sample,
            "creative_recs_count": len(cre_recs),
            "comparisons_statuses": comp_statuses,
            "evidence_ref_types": ref_prefixes,
            "rationale_pattern": _trunc(out_row.get("rationale", ""), 260),
        },
    }
    body = json.dumps(snippet, separators=(",", ":"), ensure_ascii=False)
    header = "<structural_exemplar note=\"PATTERN ONLY—never copy IDs/numbers\">\n"
    footer = "\n</structural_exemplar>"
    max_body = MAX_EXEMPLAR_CHARS - len(header) - len(footer)
    if len(body) > max_body:
        snippet["output_pattern"]["rationale_pattern"] = _trunc(out_row.get("rationale", ""), 120)
        snippet["question_excerpt"] = _trunc(req_row.get("question", ""), 100)
        body = json.dumps(snippet, separators=(",", ":"), ensure_ascii=False)
    if len(body) > max_body:
        body = body[: max(0, max_body - 3)] + "..."
    return f"{header}{body}{footer}"


@lru_cache(maxsize=4)
def load_sample_exemplars(dataset_dir_str: str) -> tuple[ExemplarEntry, ...]:
    """Load and cache structural signatures and compact templates from the 37 sample cases."""
    base = Path(dataset_dir_str)
    req_path = base / "sample_marketing_requests.csv"
    out_path = base / "sample_output.csv"
    if not req_path.is_file() or not out_path.is_file():
        return ()

    with req_path.open("r", encoding="utf-8", newline="") as f:
        req_map = {r["case_id"]: r for r in csv.DictReader(f)}
    with out_path.open("r", encoding="utf-8", newline="") as f:
        out_rows = list(csv.DictReader(f))

    entries: list[ExemplarEntry] = []
    for out_row in out_rows:
        cid = out_row["case_id"]
        req_row = req_map.get(cid)
        if not req_row:
            continue
        bundle = build_case_bundle(cid, base)
        sig = StructuralSignature(
            objective=str(req_row["objective"]),
            has_ad_limits=bool(bundle.get("active_ad_limits")),
            has_pending_reports=_bundle_has_pending(bundle),
            has_ab_test=bool(bundle.get("ab_tests")),
            has_unallocated=float(out_row["unallocated_budget_usd"]) > 0.0,
        )
        rendered = _format_exemplar_block(sig=sig, req_row=req_row, out_row=out_row)
        entries.append(ExemplarEntry(case_id=cid, signature=sig, rendered=rendered))
    return tuple(entries)


def compute_query_signature(bundle: dict[str, Any]) -> StructuralSignature:
    """Compute the 5-feature structural signature for the current case deterministically."""
    req = bundle["request"]
    try:
        cands = build_candidates_from_bundle(bundle)
        _, unalloc = allocate_budget(
            budget_usd=float(req["budget_usd"]),
            candidates=cands,
            objective=req["objective"],
        )
        has_unalloc = unalloc > 0.0
    except ValueError:
        # E.g. net_value cases where outcome_value_usd is specified in question/ad_limits prose rather than the column
        has_unalloc = False
    return StructuralSignature(
        objective=str(req["objective"]),
        has_ad_limits=bool(bundle.get("active_ad_limits")),
        has_pending_reports=_bundle_has_pending(bundle),
        has_ab_test=bool(bundle.get("ab_tests")),
        has_unallocated=has_unalloc,
    )


def select_structural_exemplar(
    bundle: dict[str, Any],
    *,
    dataset_dir: Path | None = None,
) -> str | None:
    """Select the closest structural exemplar strictly excluding bundle['case_id'] (leave-one-out)."""
    base = str((dataset_dir or DATASET_DIR).resolve())
    exemplars = load_sample_exemplars(base)
    if not exemplars:
        return None

    current_cid = str(bundle.get("case_id") or "")
    q_sig = compute_query_signature(bundle)

    best_score = -1
    best_entry: ExemplarEntry | None = None
    for entry in exemplars:
        if entry.case_id == current_cid:
            continue  # Leave-one-out invariant: never leak a sample case to itself
        es = entry.signature
        score = (
            (4 if es.objective == q_sig.objective else 0)
            + int(es.has_ad_limits == q_sig.has_ad_limits)
            + int(es.has_pending_reports == q_sig.has_pending_reports)
            + int(es.has_ab_test == q_sig.has_ab_test)
            + int(es.has_unallocated == q_sig.has_unallocated)
        )
        if score > best_score:
            best_score = score
            best_entry = entry

    return best_entry.rendered if best_entry is not None else None
