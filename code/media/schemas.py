"""Pydantic v2 schemas for the Phase 2 Multimodal Creative Index."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def ms_to_timestamp(ms: int) -> str:
    """Convert milliseconds to MM:SS (or MM:SS.d if non-whole seconds)."""
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 0.05:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    return f"{ms_to_timestamp(start_ms)}–{ms_to_timestamp(end_ms)}"


class SlideDetail(BaseModel):
    slide_index: int = Field(..., description="1-based slide index")
    media_file: str
    visual_summary: str
    on_screen_text_verbatim: list[str] = Field(default_factory=list)
    cta_visible: str | None = None

    @field_validator("slide_index")
    @classmethod
    def _check_slide_index(cls, v: int) -> int:
        if v < 1:
            raise ValueError("slide_index must be >= 1")
        return v


class VideoSegmentDetail(BaseModel):
    segment_start_ms: int = Field(..., description="Segment start in milliseconds (>= 0)")
    segment_end_ms: int = Field(..., description="Segment end in milliseconds (> segment_start_ms)")
    timestamp_label: str
    visual_and_action_summary: str
    on_screen_text_verbatim: list[str] = Field(default_factory=list)
    audio_or_captions: str = ""
    cta_visible: str | None = None

    @model_validator(mode="after")
    def _check_end_after_start(self) -> "VideoSegmentDetail":
        if self.segment_start_ms < 0:
            raise ValueError("segment_start_ms must be >= 0")
        if self.segment_end_ms <= self.segment_start_ms:
            raise ValueError("segment_end_ms must be greater than segment_start_ms")
        return self


class VLMCreativeExtraction(BaseModel):
    """Structured payload returned by the VLM when inspecting an image, carousel, or video."""

    language_detected: list[str] = Field(default_factory=list)
    on_screen_text_verbatim: list[str] = Field(default_factory=list)
    named_locations_or_brands: list[str] = Field(default_factory=list)
    product_and_offer_details: str = ""
    cta_visual_and_timestamp: str = ""
    visual_summary: str = ""
    slides: list[SlideDetail] = Field(default_factory=list)
    hook_0_to_3s: str | None = None
    audio_or_captions_summary: str | None = None
    segments: list[VideoSegmentDetail] = Field(default_factory=list)


class CreativeIndexEntry(BaseModel):
    """Full cached creative record keyed by ad_id."""

    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    brand: str
    media_type: Literal["text_only", "image", "carousel", "video"]
    media_files: list[str] = Field(default_factory=list)
    ad_copy: str
    cta: str

    language_detected: list[str] = Field(default_factory=list)
    on_screen_text_verbatim: list[str] = Field(default_factory=list)
    named_locations_or_brands: list[str] = Field(default_factory=list)
    product_and_offer_details: str = ""
    cta_visual_and_timestamp: str = ""
    visual_summary: str = ""

    slides: list[SlideDetail] = Field(default_factory=list)
    hook_0_to_3s: str | None = None
    audio_or_captions_summary: str | None = None
    segments: list[VideoSegmentDetail] = Field(default_factory=list)

    indexed_by_model: str
    indexed_at: str
