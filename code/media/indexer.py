"""Resumable multimodal creative indexer for all 221 ads / 88 media files."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

_CODE_ROOT = str(Path(__file__).resolve().parent.parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from config import (
    CODE_DIR,
    DATASET_DIR,
    ModelRoutingConfig,
    ProviderRPMThrottler,
    UsageTracker,
    call_with_backoff,
)
from data.db import resolve_media_files, split_media_paths
from media.schemas import (
    CreativeIndexEntry,
    SlideDetail,
    VideoSegmentDetail,
    VLMCreativeExtraction,
    format_ms_range,
)

DEFAULT_INDEX_PATH = CODE_DIR / "media" / "creative_index.json"


class MediaInspectorBackend(Protocol):
    """Pluggable VLM backend protocol for indexing and live detail inspection."""

    def extract_creative(
        self,
        *,
        ad_row: dict[str, Any],
        media_type: str,
        media_files: list[str],
        resolved_paths: list[str],
        segment_bounds: list[tuple[int, int]],
    ) -> tuple[VLMCreativeExtraction, str]: ...

    def inspect_detail(
        self,
        *,
        ad_row: dict[str, Any],
        media_type: str,
        media_files: list[str],
        resolved_paths: list[str],
        segment_bounds: list[tuple[int, int]],
        question: str,
    ) -> tuple[str, str]: ...


class GeminiMediaBackend:
    """Google GenAI multimodal backend using verified free-tier Gemini Flash slug."""

    def __init__(
        self,
        *,
        config: ModelRoutingConfig | None = None,
        throttler: ProviderRPMThrottler | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        self.config = config or ModelRoutingConfig.from_env()
        self.throttler = throttler or ProviderRPMThrottler(self.config)
        self.tracker = tracker or UsageTracker(config=self.config)
        self.model_spec = self.config.media_model
        self.bare_model = self.model_spec.split(":", 1)[-1]
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required in .env for live multimodal calls.")
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def _build_media_parts(self, resolved_paths: list[str], media_type: str) -> list[Any]:
        from google.genai import types

        mime = "video/mp4" if media_type == "video" else "image/jpeg"
        parts: list[Any] = []
        for idx, fpath in enumerate(resolved_paths, start=1):
            raw = Path(fpath).read_bytes()
            if media_type == "carousel":
                parts.append(f"Slide {idx} ({Path(fpath).name}):")
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
        return parts

    def extract_creative(
        self,
        *,
        ad_row: dict[str, Any],
        media_type: str,
        media_files: list[str],
        resolved_paths: list[str],
        segment_bounds: list[tuple[int, int]],
    ) -> tuple[VLMCreativeExtraction, str]:
        from google.genai import types

        seg_text = ""
        if media_type == "video":
            if segment_bounds:
                formatted = [f"[{s}ms-{e}ms ({format_ms_range(s, e)})]" for s, e in segment_bounds]
                seg_text = (
                    "Exact millisecond video_segment_metrics boundaries to align 1-to-1 in `segments`: "
                    + ", ".join(formatted)
                )
            else:
                seg_text = "No pre-recorded segment boundaries exist; output an ordered scene timeline in `segments`."

        carousel_note = ""
        if media_type == "carousel":
            carousel_note = f"This is an ordered {len(media_files)}-slide carousel. Populate `slides` 1..{len(media_files)} in exact order."

        prompt = (
            "Analyze this ad creative carefully for a marketing compliance & optimization audit.\n"
            f"Brand: {ad_row.get('brand') or ''} | Media type: {media_type}\n"
            f"Ad copy: {ad_row.get('ad_copy') or ''}\n"
            f"CTA button: {ad_row.get('cta') or ''}\n"
            f"{carousel_note}\n"
            f"{seg_text}\n"
            "Extract: detected languages (copy + on-screen text + audio), verbatim on-screen text, "
            "any named cities/stores/brands/models, product/offer details, visual CTA & timestamp, "
            "concise visual summary, and for videos specifically describe the 0-3s hooking period (`hook_0_to_3s`), "
            "audio/captions summary, and exact segment breakdowns."
        )
        parts = self._build_media_parts(resolved_paths, media_type)
        contents = [prompt, *parts]

        def _invoke() -> Any:
            return self.client.models.generate_content(
                model=self.bare_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VLMCreativeExtraction,
                    temperature=0.0,
                ),
            )

        resp = call_with_backoff(
            _invoke, config=self.config, throttler=self.throttler, model_spec=self.model_spec
        )
        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            self.tracker.record(
                self.model_spec,
                input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                case_id=ad_row["ad_id"],
            )
        parsed = VLMCreativeExtraction.model_validate_json(resp.text)
        # Ensure carousel media_file names and video segment bounds stay exact
        if media_type == "carousel" and len(parsed.slides) == len(media_files):
            for i, slide in enumerate(parsed.slides):
                slide.slide_index = i + 1
                slide.media_file = media_files[i]
        if media_type == "video" and segment_bounds and len(parsed.segments) == len(segment_bounds):
            for (s, e), seg in zip(segment_bounds, parsed.segments):
                seg.segment_start_ms = s
                seg.segment_end_ms = e
                seg.timestamp_label = format_ms_range(s, e)
        return parsed, self.model_spec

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
        seg_hint = ""
        if media_type == "video" and segment_bounds:
            seg_hint = " Known millisecond windows: " + ", ".join(
                f"{s}-{e}ms ({format_ms_range(s, e)})" for s, e in segment_bounds
            )
        prompt = (
            f"Inspect this ad creative ({ad_row['ad_id']}, {ad_row.get('brand') or ''}, type={media_type}).\n"
            f"Ad copy: {ad_row.get('ad_copy') or ''} | CTA: {ad_row.get('cta') or ''}.{seg_hint}\n"
            f"Answer this specific question factually with exact timestamps, slide numbers, or verbatim copy/visual details:\n{question}"
        )
        parts = self._build_media_parts(resolved_paths, media_type)

        def _invoke() -> Any:
            return self.client.models.generate_content(
                model=self.bare_model,
                contents=[prompt, *parts],
            )

        resp = call_with_backoff(
            _invoke, config=self.config, throttler=self.throttler, model_spec=self.model_spec
        )
        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            self.tracker.record(
                self.model_spec,
                input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                case_id=ad_row["ad_id"],
            )
        return (resp.text or "").strip(), self.model_spec


def _detect_copy_languages(text: str) -> list[str]:
    langs: list[str] = []
    if re.search(r"[\u0c00-\u0c7f]", text):
        langs.append("te")
    if re.search(r"[\u0900-\u097f]", text):
        langs.append("hi/mr")
    if re.search(r"[\uac00-\ud7af]", text):
        langs.append("ko")
    if re.search(r"[A-Za-z]", text):
        langs.append("en")
    return langs or ["unknown"]


def classify_media_type(media_files: list[str]) -> str:
    if not media_files:
        return "text_only"
    if len(media_files) > 1:
        return "carousel"
    if media_files[0].lower().endswith(".mp4"):
        return "video"
    return "image"


def load_ads_and_segment_bounds(
    dataset_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[int, int]]]]:
    """Load all 221 ads and per-ad distinct millisecond segment boundaries."""
    base = dataset_dir or DATASET_DIR
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(f"ATTACH DATABASE '{(base / 'ads.sqlite').as_posix()}' AS ads_db")
    conn.execute(f"ATTACH DATABASE '{(base / 'delivery_report.sqlite').as_posix()}' AS deliv_db")
    conn.execute(f"ATTACH DATABASE '{(base / 'video_segment_metrics.sqlite').as_posix()}' AS vseg_db")
    try:
        ads = [dict(r) for r in conn.execute("SELECT * FROM ads_db.ads ORDER BY ad_id").fetchall()]
        seg_rows = conn.execute(
            """
            SELECT DISTINCT d.ad_id, v.segment_start_ms, v.segment_end_ms
            FROM vseg_db.video_segment_metrics v
            JOIN deliv_db.delivery_report d ON v.delivery_id = d.delivery_id
            ORDER BY d.ad_id, v.segment_start_ms, v.segment_end_ms
            """
        ).fetchall()
    finally:
        conn.close()

    seg_map: dict[str, list[tuple[int, int]]] = {}
    for r in seg_rows:
        seg_map.setdefault(r["ad_id"], []).append((int(r["segment_start_ms"]), int(r["segment_end_ms"])))
    return ads, seg_map


def load_creative_index_cache(cache_path: Path | None = None) -> dict[str, CreativeIndexEntry]:
    path = cache_path or DEFAULT_INDEX_PATH
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: CreativeIndexEntry.model_validate(v) for k, v in raw.items()}


def save_creative_index_cache(cache: dict[str, CreativeIndexEntry], cache_path: Path | None = None) -> None:
    path = cache_path or DEFAULT_INDEX_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: cache[k].model_dump(mode="json") for k in sorted(cache)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_text_only_entry(ad_row: dict[str, Any]) -> CreativeIndexEntry:
    copy_text = ad_row.get("ad_copy") or ""
    return CreativeIndexEntry(
        ad_id=ad_row["ad_id"],
        campaign_id=ad_row["campaign_id"],
        ad_source=ad_row["ad_source"],
        brand=ad_row["brand"],
        media_type="text_only",
        media_files=[],
        ad_copy=copy_text,
        cta=ad_row.get("cta") or "",
        language_detected=_detect_copy_languages(copy_text),
        on_screen_text_verbatim=[],
        named_locations_or_brands=[ad_row["brand"]] if ad_row.get("brand") else [],
        product_and_offer_details=copy_text,
        cta_visual_and_timestamp=f"Button CTA only: {ad_row.get('cta') or ''}",
        visual_summary="Text-only ad (no image or video attachment).",
        indexed_by_model="deterministic:text_only",
        indexed_at=datetime.now(timezone.utc).isoformat(),
    )


def run_creative_indexer(
    *,
    dataset_dir: Path | None = None,
    cache_path: Path | None = None,
    backend: MediaInspectorBackend | None = None,
    text_only_only: bool = False,
    limit: int | None = None,
) -> dict[str, CreativeIndexEntry]:
    """Index ads resumably, saving after every ad and deduplicating identical media+segment payloads."""
    base = dataset_dir or DATASET_DIR
    out_path = cache_path or DEFAULT_INDEX_PATH
    ads, seg_map = load_ads_and_segment_bounds(base)
    cache = load_creative_index_cache(out_path)

    # Reuse VLM extraction across ads sharing the exact same (media_files, segment_bounds)
    media_sig_cache: dict[tuple[tuple[str, ...], tuple[tuple[int, int], ...]], tuple[VLMCreativeExtraction, str]] = {}
    for entry in cache.values():
        if entry.media_files:
            bounds = tuple((s.segment_start_ms, s.segment_end_ms) for s in entry.segments)
            sig = (tuple(entry.media_files), bounds)
            if sig not in media_sig_cache:
                media_sig_cache[sig] = (
                    VLMCreativeExtraction(
                        language_detected=entry.language_detected,
                        on_screen_text_verbatim=entry.on_screen_text_verbatim,
                        named_locations_or_brands=entry.named_locations_or_brands,
                        product_and_offer_details=entry.product_and_offer_details,
                        cta_visual_and_timestamp=entry.cta_visual_and_timestamp,
                        visual_summary=entry.visual_summary,
                        slides=entry.slides,
                        hook_0_to_3s=entry.hook_0_to_3s,
                        audio_or_captions_summary=entry.audio_or_captions_summary,
                        segments=entry.segments,
                    ),
                    entry.indexed_by_model,
                )

    active_backend = backend
    processed = 0
    for ad in ads:
        ad_id = ad["ad_id"]
        if ad_id in cache:
            continue
        if limit is not None and processed >= limit:
            break

        media_files = split_media_paths(ad.get("media_path"))
        media_type = classify_media_type(media_files)

        if media_type == "text_only":
            cache[ad_id] = build_text_only_entry(ad)
            save_creative_index_cache(cache, out_path)
            processed += 1
            continue

        if text_only_only:
            continue

        resolved_paths = resolve_media_files(media_files, base)
        seg_bounds = seg_map.get(ad_id, [])
        sig = (tuple(media_files), tuple(seg_bounds))

        if sig in media_sig_cache:
            extraction, model_used = media_sig_cache[sig]
        else:
            if active_backend is None:
                active_backend = GeminiMediaBackend()
            extraction, model_used = active_backend.extract_creative(
                ad_row=ad,
                media_type=media_type,
                media_files=media_files,
                resolved_paths=resolved_paths,
                segment_bounds=seg_bounds,
            )
            media_sig_cache[sig] = (extraction, model_used)

        langs = list(dict.fromkeys([*_detect_copy_languages(ad.get("ad_copy") or ""), *extraction.language_detected]))
        cache[ad_id] = CreativeIndexEntry(
            ad_id=ad_id,
            campaign_id=ad["campaign_id"],
            ad_source=ad["ad_source"],
            brand=ad["brand"],
            media_type=media_type,  # type: ignore[arg-type]
            media_files=media_files,
            ad_copy=ad.get("ad_copy") or "",
            cta=ad.get("cta") or "",
            language_detected=langs,
            on_screen_text_verbatim=extraction.on_screen_text_verbatim,
            named_locations_or_brands=extraction.named_locations_or_brands,
            product_and_offer_details=extraction.product_and_offer_details,
            cta_visual_and_timestamp=extraction.cta_visual_and_timestamp,
            visual_summary=extraction.visual_summary,
            slides=extraction.slides,
            hook_0_to_3s=extraction.hook_0_to_3s,
            audio_or_captions_summary=extraction.audio_or_captions_summary,
            segments=extraction.segments,
            indexed_by_model=model_used,
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )
        save_creative_index_cache(cache, out_path)
        processed += 1

    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Index ad creatives into creative_index.json")
    parser.add_argument("--text-only", action="store_true", help="Only populate deterministic text-only ads")
    parser.add_argument("--limit", type=int, default=None, help="Maximum unindexed ads to process")
    args = parser.parse_args()

    tracker = UsageTracker()
    backend = None if args.text_only else GeminiMediaBackend(tracker=tracker)
    cache = run_creative_indexer(backend=backend, text_only_only=args.text_only, limit=args.limit)
    print(f"Creative index entries stored: {len(cache)} / 221")
    if not args.text_only:
        print(tracker.render_usage_report_md())


if __name__ == "__main__":
    main()
