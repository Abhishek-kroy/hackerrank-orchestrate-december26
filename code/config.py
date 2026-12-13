"""Runtime configuration, model routing, RPM throttling, and token/cost tracking."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, Field

T = TypeVar("T")

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
TRACES_DIR = REPO_ROOT / "traces"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
EVALUATION_DIR = REPO_ROOT / "evaluation"
CODE_EVALUATION_DIR = CODE_DIR / "evaluation"
OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"

load_dotenv(REPO_ROOT / ".env", override=False)

# Default approximate per-1M-token USD pricing (override via MODEL_PRICING_OVERRIDES_JSON in .env)
DEFAULT_MODEL_PRICING: dict[str, dict[str, float]] = {
    "google:gemini-3.8-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "google:gemini-3.5-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "google:gemini-3.1-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "google:gemini-2.5-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "google:gemini-2.5-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "google:gemini-2.5-pro": {"input_per_1m": 1.25, "output_per_1m": 10.00},
    "google-gla:gemini-2.5-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "google-gla:gemini-2.5-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "google-gla:gemini-2.5-pro": {"input_per_1m": 1.25, "output_per_1m": 10.00},
    "google-gla:gemini-3.8-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "google-gla:gemini-3.5-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "google-gla:gemini-3.1-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "mistral:mistral-large-latest": {"input_per_1m": 2.00, "output_per_1m": 6.00},
    "mistral:mistral-small-latest": {"input_per_1m": 0.10, "output_per_1m": 0.30},
    "nvidia:openai/gpt-oss-120b": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "nvidia:deepseek-ai/deepseek-v4.1-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "kilo:nvidia/nemotron-3.5-super-vl:free": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    "kilo:nvidia/nemotron-3-ultra-550b-a55b:free": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    "kilo:kilo-auto/free": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    "groq:openai/gpt-oss-120b": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "groq:openai/gpt-oss-20b": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "groq:llama-3.3-70b-versatile": {"input_per_1m": 0.59, "output_per_1m": 0.79},
    "openai:gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "openai:gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00},
}


class ModelRoutingConfig(BaseModel):
    """100% env-driven model routing and rate-limit configuration."""

    media_model: str = Field(default_factory=lambda: os.getenv("MEDIA_MODEL", "google:gemini-3.5-flash-lite"))
    agent_model: str = Field(default_factory=lambda: os.getenv("AGENT_MODEL", "mistral:mistral-large-latest"))
    extractor_model: str = Field(default_factory=lambda: os.getenv("EXTRACTOR_MODEL", "google:gemini-3.5-flash-lite"))
    fallback_model: str | None = Field(
        default_factory=lambda: os.getenv("FALLBACK_MODEL", "google:gemini-3.1-flash-lite") or None
    )
    judge_model: str = Field(default_factory=lambda: os.getenv("JUDGE_MODEL", "groq:openai/gpt-oss-120b"))
    judge_fallback_model: str | None = Field(
        default_factory=lambda: os.getenv("JUDGE_FALLBACK_MODEL", "mistral:mistral-large-latest") or None
    )
    escalation_model: str | None = Field(
        default_factory=lambda: os.getenv("ESCALATION_MODEL", "groq:openai/gpt-oss-120b") or None
    )

    rpm_limit_google: int = Field(
        default_factory=lambda: int(os.getenv("RPM_LIMIT_GOOGLE") or os.getenv("RPM_LIMIT_GEMINI") or "12")
    )
    rpm_limit_gemini: int = Field(
        default_factory=lambda: int(os.getenv("RPM_LIMIT_GOOGLE") or os.getenv("RPM_LIMIT_GEMINI") or "12")
    )
    rpm_limit_groq: int = Field(default_factory=lambda: int(os.getenv("RPM_LIMIT_GROQ", "10")))
    rpm_limit_kilo: int = Field(default_factory=lambda: int(os.getenv("RPM_LIMIT_KILO", "10")))
    rpm_limit_mistral: int = Field(default_factory=lambda: int(os.getenv("RPM_LIMIT_MISTRAL", "30")))
    rpm_limit_nvidia: int = Field(default_factory=lambda: int(os.getenv("RPM_LIMIT_NVIDIA", "35")))
    rpm_limit_openai: int = Field(default_factory=lambda: int(os.getenv("RPM_LIMIT_OPENAI", "25")))

    max_retries: int = Field(default_factory=lambda: int(os.getenv("MAX_RETRIES", "5")))
    backoff_min_seconds: float = Field(default_factory=lambda: float(os.getenv("BACKOFF_MIN_SECONDS", "2.0")))
    backoff_max_seconds: float = Field(default_factory=lambda: float(os.getenv("BACKOFF_MAX_SECONDS", "60.0")))
    request_timeout_seconds: float = Field(default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_SECONDS", "90.0")))

    openai_base_url: str | None = Field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    pricing_overrides: dict[str, dict[str, float]] = Field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "ModelRoutingConfig":
        raw_overrides = os.getenv("MODEL_PRICING_OVERRIDES_JSON", "{}").strip() or "{}"
        overrides = json.loads(raw_overrides)
        return cls(pricing_overrides=overrides)

    def rpm_for_model(self, model_spec: str) -> int:
        provider = model_spec.split(":", 1)[0].lower()
        if provider in ("google-gla", "google-vertex", "gemini", "google"):
            return self.rpm_limit_google
        if provider == "groq":
            return self.rpm_limit_groq
        if provider == "kilo":
            return self.rpm_limit_kilo
        if provider == "mistral":
            return self.rpm_limit_mistral
        if provider == "nvidia":
            return self.rpm_limit_nvidia
        return self.rpm_limit_openai

    def pricing_for_model(self, model_spec: str) -> dict[str, float]:
        if model_spec in self.pricing_overrides:
            return self.pricing_overrides[model_spec]
        if model_spec in DEFAULT_MODEL_PRICING:
            return DEFAULT_MODEL_PRICING[model_spec]
        # Match by bare model suffix if provider prefix differs
        bare = model_spec.split(":", 1)[-1]
        for key, val in {**DEFAULT_MODEL_PRICING, **self.pricing_overrides}.items():
            if key.split(":", 1)[-1] == bare:
                return val
        return {"input_per_1m": 0.0, "output_per_1m": 0.0}


class ProviderRPMThrottler:
    """Thread-safe sliding-window RPM throttler keyed by provider prefix."""

    def __init__(self, config: ModelRoutingConfig | None = None) -> None:
        self.config = config or ModelRoutingConfig.from_env()
        self._lock = threading.Lock()
        self._windows: dict[str, deque[float]] = {}

    @staticmethod
    def _provider_key(model_spec: str) -> str:
        return model_spec.split(":", 1)[0].lower()

    def acquire(self, model_spec: str) -> float:
        """Block until a request slot is available; returns seconds waited."""
        rpm = max(1, self.config.rpm_for_model(model_spec))
        provider = self._provider_key(model_spec)
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                q = self._windows.setdefault(provider, deque())
                while q and (now - q[0]) >= 60.0:
                    q.popleft()
                if len(q) < rpm:
                    q.append(now)
                    return waited
                sleep_for = max(0.05, 60.0 - (now - q[0]) + 0.05)
            time.sleep(sleep_for)
            waited += sleep_for


def _is_quota_exceeded_error(exc: BaseException) -> bool:
    """Detect daily quota exhaustion (fail fast instead of sleeping repeatedly)."""
    from pydantic_ai.exceptions import FallbackExceptionGroup, ModelQuotaExceededError

    if isinstance(exc, ModelQuotaExceededError):
        return True
    if isinstance(exc, FallbackExceptionGroup):
        return bool(exc.exceptions) and all(_is_quota_exceeded_error(e) for e in exc.exceptions)
    msg = str(exc).lower()
    return "quota exceeded" in msg or "exceeded your current quota" in msg or "requests per day" in msg


def call_with_backoff(
    fn: Callable[[], T],
    *,
    config: ModelRoutingConfig,
    throttler: ProviderRPMThrottler | None = None,
    model_spec: str = "",
) -> T:
    """Execute a callable with RPM throttling and backoff; fail fast on daily quota exhaustion."""
    last_exc: Exception | None = None
    delay = config.backoff_min_seconds
    for attempt in range(max(1, config.max_retries)):
        if throttler and model_spec:
            throttler.acquire(model_spec)
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            from pydantic_ai.exceptions import UnexpectedModelBehavior

            if _is_quota_exceeded_error(exc) or isinstance(exc, UnexpectedModelBehavior):
                raise
            last_exc = exc
            if attempt + 1 >= config.max_retries:
                break
            sleep_secs = min(delay, config.backoff_max_seconds)
            short_err = " ".join(str(exc).splitlines())[:160]
            print(
                f"[retry attempt {attempt + 1}] sleeping {sleep_secs:.1f}s: {type(exc).__name__}: {short_err}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_secs)
            delay = min(delay * 2.0, config.backoff_max_seconds)
    assert last_exc is not None
    raise last_exc


def _has_provider_api_key(model_spec: str) -> bool:
    """Return True if the required API key env var for model_spec's provider is non-empty."""
    provider = model_spec.split(":", 1)[0].lower() if ":" in model_spec else ""
    if provider in ("google-gla", "gemini", "google"):
        return bool(os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip())
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY", "").strip())
    if provider == "mistral":
        return bool(os.getenv("MISTRAL_API_KEY", "").strip())
    if provider == "nvidia":
        return bool(os.getenv("NVIDIA_API_KEY", "").strip())
    if provider == "kilo":
        return True
    if provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY", "").strip())
    if provider == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    return True


def build_pydantic_ai_model(
    model_spec: str,
    fallback_spec: str | None = None,
    config: ModelRoutingConfig | None = None,
) -> Any:
    """Build a pydantic-ai model (with optional FallbackModel) from provider:model strings."""
    from pydantic_ai.models.fallback import FallbackModel

    cfg = config or ModelRoutingConfig.from_env()

    def _make_openai_compat(model_slug: str, base_url: str, api_key: str) -> Any:
        from openai import AsyncOpenAI
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.profiles.openai import OpenAIModelProfile
        from pydantic_ai.providers.openai import OpenAIProvider

        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=45.0,
            max_retries=0,
        )
        # Disable response_format={"type":"json_object"} so OpenAI-compatible gateways
        # do not suppress tool_calls when PromptedOutput is used alongside tools.
        profile = OpenAIModelProfile(supports_json_object_output=False)
        return OpenAIChatModel(model_slug, provider=OpenAIProvider(openai_client=client), profile=profile)

    def _resolve_single(spec: str) -> Any:
        # Normalize legacy pydantic-ai 'google-gla:' prefix to 'google:' for pydantic-ai >= 2.x
        if spec.startswith("google-gla:"):
            spec = "google:" + spec.split(":", 1)[1]
        if spec.startswith("nvidia:"):
            return _make_openai_compat(
                spec.split(":", 1)[1],
                "https://integrate.api.nvidia.com/v1",
                os.getenv("NVIDIA_API_KEY", ""),
            )
        if spec.startswith("kilo:"):
            return _make_openai_compat(
                spec.split(":", 1)[1],
                "https://api.kilo.ai/api/gateway",
                os.environ.get("KILO_API_KEY") or "anonymous",
            )
        if spec.startswith("openai:") and cfg.openai_base_url:
            return _make_openai_compat(
                spec.split(":", 1)[1],
                cfg.openai_base_url,
                os.getenv("OPENAI_API_KEY", ""),
            )
        return spec

    primary = _resolve_single(model_spec)
    if fallback_spec and fallback_spec != model_spec and _has_provider_api_key(fallback_spec):
        return FallbackModel(primary, _resolve_single(fallback_spec))
    return primary


@dataclass
class ModelUsageStats:
    """Accumulated call, token, and cost metrics for one model."""

    provider: str
    model_name: str
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageTracker:
    """Thread-safe token and cost accumulator for usage_report.md generation."""

    config: ModelRoutingConfig = field(default_factory=ModelRoutingConfig.from_env)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _stats: dict[str, ModelUsageStats] = field(default_factory=dict, init=False)
    _case_ids: set[str] = field(default_factory=set, init=False)

    def record(
        self,
        model_spec: str,
        *,
        input_tokens: int,
        output_tokens: int,
        case_id: str | None = None,
        calls: int = 1,
    ) -> None:
        provider, model_name = (model_spec.split(":", 1) + [""])[:2] if ":" in model_spec else ("unknown", model_spec)
        pricing = self.config.pricing_for_model(model_spec)
        cost = (
            (input_tokens / 1_000_000.0) * pricing.get("input_per_1m", 0.0)
            + (output_tokens / 1_000_000.0) * pricing.get("output_per_1m", 0.0)
        )
        with self._lock:
            key = f"{provider}:{model_name}"
            if key not in self._stats:
                self._stats[key] = ModelUsageStats(provider=provider, model_name=model_name)
            entry = self._stats[key]
            entry.model_calls += calls
            entry.input_tokens += max(0, int(input_tokens))
            entry.output_tokens += max(0, int(output_tokens))
            entry.estimated_cost_usd += cost
            if case_id:
                self._case_ids.add(case_id)

    def snapshot(self) -> dict[str, ModelUsageStats]:
        with self._lock:
            return {k: ModelUsageStats(**v.__dict__) for k, v in self._stats.items()}

    def render_usage_report_md(self, num_requests: int | None = None) -> str:
        """Render evaluation/usage_report.md per problem_statement.md requirements."""
        snap = self.snapshot()
        req_count = num_requests if num_requests is not None else max(1, len(self._case_ids))
        total_calls = sum(s.model_calls for s in snap.values())
        total_in = sum(s.input_tokens for s in snap.values())
        total_out = sum(s.output_tokens for s in snap.values())
        total_tokens = total_in + total_out
        total_cost = sum(s.estimated_cost_usd for s in snap.values())

        avg_tokens = total_tokens / req_count if req_count > 0 else 0.0
        avg_cost = total_cost / req_count if req_count > 0 else 0.0

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Requests in Run:** {req_count}",
            f"- **Total Model Calls:** {total_calls}",
            f"- **Total Input Tokens:** {total_in:,}",
            f"- **Total Output Tokens:** {total_out:,}",
            f"- **Total Tokens:** {total_tokens:,}",
            f"- **Average Tokens per Request:** {avg_tokens:,.2f}",
            f"- **Estimated Total Cost (USD):** ${total_cost:.6f}",
            f"- **Estimated Cost per Request (USD):** ${avg_cost:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in sorted(snap.values(), key=lambda x: (x.provider, x.model_name)):
            lines.append(
                f"| {s.provider} | {s.model_name} | {s.model_calls} | {s.input_tokens:,} | "
                f"{s.output_tokens:,} | {s.total_tokens:,} | ${s.estimated_cost_usd:.6f} |"
            )
        lines.append("")
        return "\n".join(lines)


def parse_shard_spec(shard: str) -> tuple[int, int]:
    """Parse 1-indexed 'K/N' shard spec and enforce 1 <= K <= N."""
    raw = (shard or "").strip()
    if "/" not in raw:
        raise ValueError(f"Invalid --shard '{shard}'; expected 'K/N' with 1 <= K <= N.")
    k_str, n_str = raw.split("/", 1)
    try:
        k = int(k_str.strip())
        n = int(n_str.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid --shard '{shard}'; K and N must be integers.") from exc
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Invalid --shard '{shard}'; must satisfy 1 <= K <= N.")
    return k, n


def slice_for_shard(items: list[T], shard: str) -> tuple[list[T], tuple[int, int]]:
    """Partition an ordered list into N contiguous non-overlapping chunks and return chunk K."""
    k, n = parse_shard_spec(shard)
    total = len(items)
    base, rem = divmod(total, n)
    start = (k - 1) * base + min(k - 1, rem)
    end = start + base + (1 if k - 1 < rem else 0)
    return items[start:end], (k, n)
