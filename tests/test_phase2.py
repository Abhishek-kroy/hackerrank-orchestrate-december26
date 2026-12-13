"""Phase 2 exit-gate verification tests (offline/mocked + optional live_api marker)."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from config import DATASET_DIR, ModelRoutingConfig, UsageTracker
from media.indexer import (
    DEFAULT_INDEX_PATH,
    GeminiMediaBackend,
    load_ads_and_segment_bounds,
    load_creative_index_cache,
    run_creative_indexer,
)
from media.schemas import (
    CreativeIndexEntry,
    SlideDetail,
    VideoSegmentDetail,
    VLMCreativeExtraction,
    format_ms_range,
)
from media.tools import get_creative_index, inspect_media_detail


class FakeMediaBackend:
    """Deterministic fake VLM backend for testing all 221 ads offline."""

    def __init__(self, tracker: UsageTracker | None = None) -> None:
        self.extract_calls = 0
        self.inspect_calls = 0
        self.tracker = tracker

    def extract_creative(
        self,
        *,
        ad_row: dict[str, Any],
        media_type: str,
        media_files: list[str],
        resolved_paths: list[str],
        segment_bounds: list[tuple[int, int]],
    ) -> tuple[VLMCreativeExtraction, str]:
        self.extract_calls += 1
        assert all(Path(p).is_file() for p in resolved_paths)
        slides = []
        segments = []
        hook = None
        audio = None

        if media_type == "carousel":
            slides = [
                SlideDetail(
                    slide_index=i,
                    media_file=mf,
                    visual_summary=f"Slide {i} for {ad_row['brand']}",
                    on_screen_text_verbatim=[f"Slide {i} text"],
                    cta_visible=ad_row["cta"],
                )
                for i, mf in enumerate(media_files, start=1)
            ]
        elif media_type == "video":
            hook = "00:00–00:03 opening scene"
            audio = "Voiceover matches ad copy"
            bounds = segment_bounds or [(0, 3000), (3000, 6000)]
            segments = [
                VideoSegmentDetail(
                    segment_start_ms=s,
                    segment_end_ms=e,
                    timestamp_label=format_ms_range(s, e),
                    visual_and_action_summary=f"Action during {format_ms_range(s, e)}",
                    on_screen_text_verbatim=[],
                    audio_or_captions="",
                    cta_visible=ad_row["cta"] if idx > 0 else None,
                )
                for idx, (s, e) in enumerate(bounds)
            ]

        if self.tracker is not None:
            self.tracker.record(
                "google-gla:gemini-2.5-flash",
                input_tokens=400,
                output_tokens=150,
                case_id=ad_row["ad_id"],
            )

        return (
            VLMCreativeExtraction(
                language_detected=["en"],
                on_screen_text_verbatim=[ad_row["cta"]] if ad_row.get("cta") else [],
                named_locations_or_brands=[ad_row["brand"]] if ad_row.get("brand") else [],
                product_and_offer_details=ad_row.get("ad_copy") or "",
                cta_visual_and_timestamp=f"CTA '{ad_row.get('cta') or ''}'",
                visual_summary=f"Summary of {media_type} for {ad_row['ad_id']}",
                slides=slides,
                hook_0_to_3s=hook,
                audio_or_captions_summary=audio,
                segments=segments,
            ),
            "mock:fake-vlm",
        )

    def inspect_detail(
        self,
        *,
        ad_row: dict[str, Any],
        media_type: str,
        media_files: list[str],
        resolved_paths: list[str],
        segment_bounds: list[tuple[int, int]],
        question: str,
    ) -> tuple[str, str]:
        self.inspect_calls += 1
        assert all(Path(p).is_file() for p in resolved_paths)
        return (
            f"Inspected {ad_row['ad_id']} ({media_type}, segments={segment_bounds}): answered '{question}'",
            "mock:fake-vlm",
        )


def test_timestamp_formatting_matches_sample_output() -> None:
    assert format_ms_range(0, 3000) == "00:00–00:03"
    assert format_ms_range(3000, 4000) == "00:03–00:04"
    assert format_ms_range(0, 6173) == "00:00–00:06.2"


def test_schemas_compatible_with_gemini_t_schema() -> None:
    from google.genai import types
    from google.genai._transformers import t_schema
    from schemas.contracts import CampaignPlanRow, ExtractedCaseConstraints

    for model_cls in (VLMCreativeExtraction, CampaignPlanRow, ExtractedCaseConstraints):
        schema_obj = t_schema(None, model_cls)
        assert isinstance(schema_obj, types.Schema)

    with pytest.raises(ValueError, match="segment_end_ms must be greater than segment_start_ms"):
        VideoSegmentDetail(
            segment_start_ms=3000,
            segment_end_ms=3000,
            timestamp_label="00:03–00:03",
            visual_and_action_summary="Invalid zero-length segment",
        )


def test_deterministic_text_only_cache_and_lookup() -> None:
    cache = load_creative_index_cache(DEFAULT_INDEX_PATH)
    assert len(cache) >= 8
    for text_id in ("ad_12", "ad_58", "ad_59", "ad_60", "ad_61", "ad_62", "ad_162", "ad_163"):
        assert text_id in cache
        assert cache[text_id].media_type == "text_only"
        assert cache[text_id].indexed_by_model == "deterministic:text_only"

    entry = get_creative_index("ad_12")
    assert entry["brand"] == "Starbucks"
    assert entry["cta"] == "Install Now"


def test_full_221_ad_resumable_indexing_and_dedup(tmp_path: Path) -> None:
    tmp_cache = tmp_path / "creative_index.json"
    tracker = UsageTracker(config=ModelRoutingConfig.from_env())
    backend = FakeMediaBackend(tracker=tracker)

    # Phase A: partial run (limit=25)
    partial = run_creative_indexer(cache_path=tmp_cache, backend=backend, limit=25)
    assert len(partial) == 25
    calls_after_25 = backend.extract_calls

    # Phase B: resume remaining ads to 221/221
    full = run_creative_indexer(cache_path=tmp_cache, backend=backend)
    assert len(full) == 221
    assert backend.extract_calls == 114  # 213 media ads deduplicated to 114 unique (media_files, segment_bounds)
    assert backend.extract_calls >= calls_after_25

    counts = Counter(e.media_type for e in full.values())
    assert dict(counts) == {"image": 115, "carousel": 6, "video": 92, "text_only": 8}

    # Verify carousel slide counts (DailyObjects 8, CHAGEE 3)
    assert len(full["ad_36"].slides) == 8
    assert len(full["ad_103"].slides) == 3
    assert [s.slide_index for s in full["ad_36"].slides] == list(range(1, 9))

    # Verify video segment alignment on sample media-heavy ads (case_01/34, case_71, case_126)
    _, seg_map = load_ads_and_segment_bounds(DATASET_DIR)
    for vid_id in ("ad_13", "ad_117", "ad_113"):
        entry = CreativeIndexEntry.model_validate(full[vid_id])
        expected_bounds = seg_map[vid_id]
        got_bounds = [(s.segment_start_ms, s.segment_end_ms) for s in entry.segments]
        assert got_bounds == expected_bounds
        assert entry.hook_0_to_3s is not None

    # Verify UsageTracker recorded 114 VLM calls
    snap = tracker.snapshot()
    assert snap["google-gla:gemini-2.5-flash"].model_calls == 114


def test_media_tools_text_image_and_video(tmp_path: Path) -> None:
    backend = FakeMediaBackend()

    # Text-only ad makes 0 VLM calls
    res_text = inspect_media_detail("ad_12", "What is the CTA?", backend=backend)
    assert res_text["media_type"] == "text_only"
    assert backend.inspect_calls == 0

    # Image ad (peer Dunkin' image)
    res_img = inspect_media_detail("ad_17", "What bundle is shown?", backend=backend)
    assert res_img["media_type"] == "image"
    assert backend.inspect_calls == 1

    # Video ad (Starbucks ad_13) includes exact segment bounds
    res_vid = inspect_media_detail("ad_13", "When does the phone shot appear?", backend=backend)
    assert res_vid["media_type"] == "video"
    assert (3000, 4000) in res_vid["segment_bounds_ms"]
    assert backend.inspect_calls == 2


@pytest.mark.live_api
def test_live_gemini_models_and_media_detail() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set")
    backend = GeminiMediaBackend()
    res_img = inspect_media_detail("ad_17", "Briefly describe the offer shown in the image.", backend=backend)
    assert res_img["answer"]
    res_vid = inspect_media_detail("ad_13", "What happens between 00:03 and 00:04?", backend=backend)
    assert res_vid["answer"]
