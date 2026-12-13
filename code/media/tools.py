"""Phase 3 agent tools for cached creative lookup and live multimodal detail inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import DATASET_DIR, UsageTracker
from data.db import resolve_media_files, split_media_paths
from media.indexer import (
    DEFAULT_INDEX_PATH,
    GeminiMediaBackend,
    MediaInspectorBackend,
    build_text_only_entry,
    classify_media_type,
    load_ads_and_segment_bounds,
    load_creative_index_cache,
)
from media.schemas import CreativeIndexEntry


def get_creative_index(
    ad_id: str,
    *,
    cache_path: Path | None = None,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Zero-cost cache lookup for an ad's indexed multimodal creative profile."""
    cache = load_creative_index_cache(cache_path or DEFAULT_INDEX_PATH)
    if ad_id in cache:
        return cache[ad_id].model_dump(mode="json")

    ads, _ = load_ads_and_segment_bounds(dataset_dir or DATASET_DIR)
    match = next((a for a in ads if a["ad_id"] == ad_id), None)
    if match is None:
        raise KeyError(f"Ad '{ad_id}' not found in ads.sqlite")

    media_files = split_media_paths(match.get("media_path"))
    if not media_files:
        return build_text_only_entry(match).model_dump(mode="json")

    raise KeyError(
        f"Ad '{ad_id}' is not yet in creative index cache ({cache_path or DEFAULT_INDEX_PATH}). "
        "Run `python code/media/indexer.py` or call inspect_media_detail(ad_id, question)."
    )


def inspect_media_detail(
    ad_id: str,
    question: str,
    *,
    dataset_dir: Path | None = None,
    backend: MediaInspectorBackend | None = None,
    tracker: UsageTracker | None = None,
) -> dict[str, Any]:
    """Live VLM inspection of an ad's exact image/carousel/video for case-specific visual/timestamp queries."""
    base = dataset_dir or DATASET_DIR
    ads, seg_map = load_ads_and_segment_bounds(base)
    ad_row = next((a for a in ads if a["ad_id"] == ad_id), None)
    if ad_row is None:
        raise KeyError(f"Ad '{ad_id}' not found in ads.sqlite")

    media_files = split_media_paths(ad_row.get("media_path"))
    media_type = classify_media_type(media_files)
    if media_type == "text_only":
        return {
            "ad_id": ad_id,
            "media_type": "text_only",
            "answer": f"Text-only ad. Copy: {ad_row['ad_copy']} | CTA: {ad_row['cta']}",
            "model_used": "deterministic:text_only",
        }

    resolved_paths = resolve_media_files(media_files, base)
    seg_bounds = seg_map.get(ad_id, [])
    active_backend = backend or GeminiMediaBackend(tracker=tracker)
    answer, model_used = active_backend.inspect_detail(
        ad_row=ad_row,
        media_type=media_type,
        media_files=media_files,
        resolved_paths=resolved_paths,
        segment_bounds=seg_bounds,
        question=question,
    )
    return {
        "ad_id": ad_id,
        "media_type": media_type,
        "media_files": media_files,
        "segment_bounds_ms": seg_bounds,
        "answer": answer,
        "model_used": model_used,
    }
