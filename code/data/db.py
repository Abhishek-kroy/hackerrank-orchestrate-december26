"""Deterministic SQLite & CSV retrieval layer with strict as_of cutoffs and snapshot dedup."""

from __future__ import annotations

import csv
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import DATASET_DIR
from data.briefs import CampaignBrief, get_campaign_brief

NUMERIC_SUFFIX_RE = re.compile(r"(\d+)$")
DELIVERY_ID_MENTION_RE = re.compile(r"\bdelivery_\d+\b")


def numeric_id_suffix(identifier: str) -> int:
    """Extract trailing integer suffix for deterministic tie-breaking (not lexicographic)."""
    m = NUMERIC_SUFFIX_RE.search(identifier or "")
    return int(m.group(1)) if m else 0


def split_media_paths(media_path: str | None) -> list[str]:
    """Split single or newline-separated carousel media paths cleanly."""
    if not media_path or not media_path.strip():
        return []
    return [part.strip() for part in media_path.splitlines() if part.strip()]


def resolve_media_files(media_paths: list[str], dataset_dir: Path | None = None) -> list[str]:
    """Resolve dataset-relative media paths to existing filesystem paths."""
    base = dataset_dir or DATASET_DIR
    resolved: list[str] = []
    for rel in media_paths:
        p = base / rel
        if not p.is_file():
            raise FileNotFoundError(f"Referenced media file not found: {p}")
        resolved.append(str(p))
    return resolved


def _connect_all(dataset_dir: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for db_name in (
        "case_scopes",
        "ads",
        "ad_limits",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
    ):
        db_path = (dataset_dir / f"{db_name}.sqlite").as_posix()
        conn.execute(f"ATTACH DATABASE '{db_path}' AS {db_name}_db")
    return conn


@lru_cache(maxsize=4)
def load_requests(dataset_dir_str: str | None = None) -> dict[str, dict[str, str]]:
    """Load both scored marketing_requests.csv and sample_marketing_requests.csv keyed by case_id."""
    base = Path(dataset_dir_str) if dataset_dir_str else DATASET_DIR
    requests: dict[str, dict[str, str]] = {}
    for fname in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        path = base / fname
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["_source_csv"] = fname
                requests[row["case_id"]] = row
    return requests


def get_request(case_id: str, dataset_dir: Path | None = None) -> dict[str, str]:
    reqs = load_requests(str(dataset_dir or DATASET_DIR))
    if case_id not in reqs:
        raise KeyError(f"Request '{case_id}' not found in sample or scored CSVs")
    return reqs[case_id]


def _dedupe_outcome_reports(rows: list[dict[str, Any]], as_of: str) -> list[dict[str, Any]]:
    """Filter reported_on <= as_of and keep latest (reported_on, numeric report_id) per (delivery_id, event)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        rep = r.get("reported_on")
        if rep and rep > as_of:
            continue
        grouped.setdefault((r["delivery_id"], r["event"]), []).append(r)

    result: list[dict[str, Any]] = []
    for key in sorted(grouped):
        best = max(
            grouped[key],
            key=lambda x: (x.get("reported_on") or "", numeric_id_suffix(x["report_id"])),
        )
        item = dict(best)
        if item["count"] is not None:
            item["status"] = "confirmed"
        elif item.get("settles_on") and item["settles_on"] > as_of:
            item["status"] = "pending"
        else:
            item["status"] = "unavailable"
        result.append(item)
    return result


def _dedupe_secondary_reports(rows: list[dict[str, Any]], as_of: str) -> list[dict[str, Any]]:
    """Filter reported_on <= as_of and keep latest (reported_on, numeric report_id) per (delivery_id, metric)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        rep = r.get("reported_on")
        if rep and rep > as_of:
            continue
        grouped.setdefault((r["delivery_id"], r["metric"]), []).append(r)

    result: list[dict[str, Any]] = []
    for key in sorted(grouped):
        best = max(
            grouped[key],
            key=lambda x: (x.get("reported_on") or "", numeric_id_suffix(x["report_id"])),
        )
        item = dict(best)
        if item["numerator"] is not None and item["denominator"] not in (None, 0):
            item["status"] = "confirmed"
        elif item["numerator"] is None and item.get("settles_on") and item["settles_on"] > as_of:
            item["status"] = "pending"
        else:
            item["status"] = "unavailable"
        result.append(item)
    return result


def _resolve_ad_limits(
    rows: list[dict[str, Any]],
    as_of: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Return (active_limits_by_scope_ad, scheduled_future_limits) enforcing reported_on <= as_of."""
    visible = [r for r in rows if (r.get("reported_on") or "") <= as_of]
    active_candidates: dict[tuple[str, str], list[dict[str, Any]]] = {}
    scheduled_future: list[dict[str, Any]] = []

    for r in visible:
        eff = r.get("effective_on") or ""
        if eff <= as_of:
            active_candidates.setdefault((r["scope_id"], r["ad_id"]), []).append(r)
        else:
            scheduled_future.append(dict(r))

    active: dict[tuple[str, str], dict[str, Any]] = {}
    for key, items in active_candidates.items():
        best = max(
            items,
            key=lambda x: (x.get("effective_on") or "", numeric_id_suffix(x["limit_id"])),
        )
        active[key] = dict(best)

    scheduled_future.sort(key=lambda x: (x.get("effective_on") or "", numeric_id_suffix(x["limit_id"])))
    return active, scheduled_future


def get_peer_evidence(
    *,
    campaign_id: str | None = None,
    delivery_ids: list[str] | None = None,
    brand: str | None = None,
    as_of: str | None = None,
    dataset_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Lookup peer deliveries (ad_source = 'peer', case_id IS NULL) by delivery_id, brand, or campaign_id."""
    base = dataset_dir or DATASET_DIR
    conn = _connect_all(base)
    try:
        where_clauses = ["a.ad_source = 'peer'"]
        params: list[Any] = []
        or_filters: list[str] = []
        if delivery_ids:
            placeholders = ",".join("?" for _ in delivery_ids)
            or_filters.append(f"d.delivery_id IN ({placeholders})")
            params.extend(delivery_ids)
        if brand:
            or_filters.append("LOWER(a.brand) = LOWER(?)")
            params.append(brand)
        if campaign_id:
            or_filters.append("a.campaign_id = ?")
            params.append(campaign_id)
        if or_filters:
            where_clauses.append("(" + " OR ".join(or_filters) + ")")
        if as_of:
            where_clauses.append("d.delivery_date <= ?")
            params.append(as_of)

        sql = f"""
            SELECT d.*, a.campaign_id, a.ad_copy, a.cta, a.media_path, a.ad_source, a.brand,
                   s.country, s.region, s.audience, s.platform, s.channel, s.device, s.os, s.language, s.age_band,
                   s.case_id AS scope_case_id, s.eligible AS scope_eligible
            FROM delivery_report_db.delivery_report d
            JOIN ads_db.ads a ON d.ad_id = a.ad_id
            JOIN case_scopes_db.case_scopes s ON d.scope_id = s.scope_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY d.delivery_date, d.delivery_id
        """
        deliveries = [dict(r) for r in conn.execute(sql, params).fetchall()]
        if not deliveries:
            return []

        d_ids = [d["delivery_id"] for d in deliveries]
        ph = ",".join("?" for _ in d_ids)
        raw_out = [dict(r) for r in conn.execute(f"SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id IN ({ph})", d_ids).fetchall()]
        raw_sec = [dict(r) for r in conn.execute(f"SELECT * FROM secondary_reports_db.secondary_reports WHERE delivery_id IN ({ph})", d_ids).fetchall()]

        eff_as_of = as_of or "9999-12-31"
        dedup_out = _dedupe_outcome_reports(raw_out, eff_as_of)
        dedup_sec = _dedupe_secondary_reports(raw_sec, eff_as_of)

        out_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for o in dedup_out:
            out_by_deliv.setdefault(o["delivery_id"], []).append(o)
        sec_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for s in dedup_sec:
            sec_by_deliv.setdefault(s["delivery_id"], []).append(s)

        results: list[dict[str, Any]] = []
        for d in deliveries:
            mpaths = split_media_paths(d.get("media_path"))
            d["media_paths"] = mpaths
            d["resolved_media_files"] = resolve_media_files(mpaths, base)
            d["outcomes"] = [o for o in out_by_deliv.get(d["delivery_id"], []) if o["stage"] == "outcome"]
            d["funnels"] = [o for o in out_by_deliv.get(d["delivery_id"], []) if o["stage"] == "funnel"]
            d["secondary_reports"] = sec_by_deliv.get(d["delivery_id"], [])
            results.append(d)
        return results
    finally:
        conn.close()


def build_case_bundle(case_id: str, dataset_dir: Path | None = None) -> dict[str, Any]:
    """Pre-assemble all cutoff-filtered data for one case_id in a single deterministic call."""
    base = dataset_dir or DATASET_DIR
    req = get_request(case_id, base)
    as_of = req["as_of"]
    campaign_id = req["campaign_id"]
    brief: CampaignBrief = get_campaign_brief(campaign_id, base / "campaign_briefs")

    conn = _connect_all(base)
    try:
        scopes = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes_db.case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
        scope_ids = [s["scope_id"] for s in scopes]
        scope_map = {s["scope_id"]: s for s in scopes}

        # Load deliveries strictly <= as_of for this case's scopes (excludes peer case_id IS NULL scopes)
        deliveries: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            deliveries = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT d.*, a.campaign_id, a.ad_source, a.brand
                    FROM delivery_report_db.delivery_report d
                    JOIN ads_db.ads a ON d.ad_id = a.ad_id
                    WHERE d.scope_id IN ({ph}) AND d.delivery_date <= ?
                    ORDER BY d.delivery_date, d.delivery_id
                    """,
                    (*scope_ids, as_of),
                ).fetchall()
            ]

        delivery_ids = [d["delivery_id"] for d in deliveries]
        ad_ids_seen = {d["ad_id"] for d in deliveries}

        # All campaign ads (plus any ad referenced in ad_limits for this case's scopes)
        raw_limits: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            raw_limits = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM ad_limits_db.ad_limits WHERE scope_id IN ({ph})",
                    scope_ids,
                ).fetchall()
            ]
            for lim in raw_limits:
                ad_ids_seen.add(lim["ad_id"])

        active_limits, scheduled_future_limits = _resolve_ad_limits(raw_limits, as_of)

        # Fetch ads for campaign or referenced in case
        if ad_ids_seen:
            ph_ads = ",".join("?" for _ in ad_ids_seen)
            ad_rows = conn.execute(
                f"SELECT * FROM ads_db.ads WHERE campaign_id = ? OR ad_id IN ({ph_ads}) ORDER BY ad_id",
                (campaign_id, *sorted(ad_ids_seen)),
            ).fetchall()
        else:
            ad_rows = conn.execute(
                "SELECT * FROM ads_db.ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()

        ads_by_id: dict[str, dict[str, Any]] = {}
        for r in ad_rows:
            ad = dict(r)
            mpaths = split_media_paths(ad.get("media_path"))
            ad["media_paths"] = mpaths
            ad["resolved_media_files"] = resolve_media_files(mpaths, base)
            ads_by_id[ad["ad_id"]] = ad

        # Fetch & dedupe outcome_reports, secondary_reports, ab_tests, video_segment_metrics
        dedup_out: list[dict[str, Any]] = []
        dedup_sec: list[dict[str, Any]] = []
        ab_test_rows: list[dict[str, Any]] = []
        video_segments: list[dict[str, Any]] = []

        if delivery_ids:
            ph_d = ",".join("?" for _ in delivery_ids)
            raw_out = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM outcome_reports_db.outcome_reports WHERE delivery_id IN ({ph_d})",
                    delivery_ids,
                ).fetchall()
            ]
            dedup_out = _dedupe_outcome_reports(raw_out, as_of)

            raw_sec = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM secondary_reports_db.secondary_reports WHERE delivery_id IN ({ph_d})",
                    delivery_ids,
                ).fetchall()
            ]
            dedup_sec = _dedupe_secondary_reports(raw_sec, as_of)

            ab_test_rows = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM ab_tests_db.ab_tests WHERE delivery_id IN ({ph_d}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                    (*delivery_ids, as_of),
                ).fetchall()
            ]

            video_segments = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM video_segment_metrics_db.video_segment_metrics WHERE delivery_id IN ({ph_d}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                    (*delivery_ids, as_of),
                ).fetchall()
            ]

        out_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for o in dedup_out:
            out_by_deliv.setdefault(o["delivery_id"], []).append(o)
        sec_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for s in dedup_sec:
            sec_by_deliv.setdefault(s["delivery_id"], []).append(s)
        vseg_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for v in video_segments:
            vseg_by_deliv.setdefault(v["delivery_id"], []).append(v)

        enriched_deliveries: list[dict[str, Any]] = []
        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            d_copy = dict(d)
            d_copy["scope"] = scope_map.get(sid)
            d_copy["outcomes"] = [o for o in out_by_deliv.get(did, []) if o["stage"] == "outcome"]
            d_copy["funnels"] = [o for o in out_by_deliv.get(did, []) if o["stage"] == "funnel"]
            d_copy["secondary_reports"] = sec_by_deliv.get(did, [])
            d_copy["active_ad_limit"] = active_limits.get((sid, aid))
            d_copy["video_segments"] = vseg_by_deliv.get(did, [])
            enriched_deliveries.append(d_copy)

        # Group ab_tests by comparison_id
        ab_tests_grouped: dict[str, list[dict[str, Any]]] = {}
        for row in ab_test_rows:
            ab_tests_grouped.setdefault(row["comparison_id"], []).append(row)

        # Also check explicit delivery_XXXX mentions or peer brands in question
        mentioned_deliveries = DELIVERY_ID_MENTION_RE.findall(req["question"])
        peer_brands = [
            r[0]
            for r in conn.execute("SELECT DISTINCT brand FROM ads_db.ads WHERE ad_source = 'peer'").fetchall()
            if r[0]
        ]
        matched_brands = [b for b in peer_brands if b.lower() in req["question"].lower()]
    finally:
        conn.close()

    peer_evidence = get_peer_evidence(
        campaign_id=campaign_id,
        delivery_ids=mentioned_deliveries or None,
        brand=matched_brands[0] if len(matched_brands) == 1 else None,
        as_of=as_of,
        dataset_dir=base,
    )

    return {
        "case_id": case_id,
        "request": req,
        "brief": brief.model_dump(),
        "eligible_scopes": [s for s in scopes if s["eligible"] == 1],
        "ineligible_scopes": [s for s in scopes if s["eligible"] != 1],
        "ads": ads_by_id,
        "deliveries": enriched_deliveries,
        "active_ad_limits": [
            {**v, "scope_id": k[0], "ad_id": k[1]} for k, v in sorted(active_limits.items())
        ],
        "scheduled_future_limits": scheduled_future_limits,
        "ab_tests": ab_tests_grouped,
        "peer_evidence": peer_evidence,
    }
