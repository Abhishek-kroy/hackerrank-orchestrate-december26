"""Loader and parser for dataset/campaign_briefs/*.md."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from config import CAMPAIGN_BRIEFS_DIR

CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
FIELD_BULLET_RE = re.compile(r"^-\s*\*\*([^*]+)\*\*\s*(.+)$")


class CampaignBrief(BaseModel):
    campaign_id: str
    title: str
    file_name: str
    about: str
    primary_metric_text: str = ""
    qualifying_outcome_text: str = ""
    total_budget_text: str = ""
    testing_allowance_text: str = ""
    decision_deadline_text: str = ""
    raw_markdown: str


def _parse_brief_file(path: Path) -> CampaignBrief:
    raw = path.read_text(encoding="utf-8")
    m = CAMPAIGN_ID_RE.search(raw)
    if not m:
        raise ValueError(f"Missing Campaign ID in brief {path}")
    campaign_id = m.group(1).strip()

    lines = [ln.rstrip() for ln in raw.splitlines()]
    title = ""
    about_lines: list[str] = []
    fields: dict[str, str] = {}
    section = ""

    for line in lines:
        s = line.strip()
        if s.startswith("# ") and not title:
            title = s[2:].strip()
            continue
        if s.startswith("## "):
            section = s[3:].strip().lower()
            continue
        bm = FIELD_BULLET_RE.match(s)
        if bm:
            fields[bm.group(1).strip().lower()] = bm.group(2).strip()
            continue
        if section == "what the campaign is about" and s:
            about_lines.append(s)

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        file_name=path.name,
        about=" ".join(about_lines),
        primary_metric_text=fields.get("primary metric", ""),
        qualifying_outcome_text=fields.get("qualifying outcome", ""),
        total_budget_text=fields.get("total budget", ""),
        testing_allowance_text=fields.get("testing allowance", ""),
        decision_deadline_text=fields.get("decision deadline", ""),
        raw_markdown=raw,
    )


@lru_cache(maxsize=1)
def load_all_briefs(briefs_dir: Path | None = None) -> dict[str, CampaignBrief]:
    directory = briefs_dir or CAMPAIGN_BRIEFS_DIR
    briefs: dict[str, CampaignBrief] = {}
    for md_path in sorted(directory.glob("*.md")):
        brief = _parse_brief_file(md_path)
        briefs[brief.campaign_id] = brief
    return briefs


def get_campaign_brief(campaign_id: str, briefs_dir: Path | None = None) -> CampaignBrief:
    briefs = load_all_briefs(briefs_dir)
    if campaign_id not in briefs:
        raise KeyError(f"Campaign brief not found for '{campaign_id}'")
    return briefs[campaign_id]
