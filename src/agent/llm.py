"""Unified LLM factory (Gemini primary/fast vs. local Ollama GBNF) + inference telemetry + Langfuse."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from functools import lru_cache
from typing import Any, Literal, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Thread-safe accumulator tracking pure artificial RPM rate-limiter sleep time (ms)
_sleep_lock = threading.Lock()
_rate_limit_wait_ms_total = 0.0

# Thread-safe accumulator tracking per-query Ollama GBNF + Gemini token telemetry
_telem_lock = threading.Lock()
_query_telemetry: dict[str, Any] = {}


def _empty_telemetry() -> dict[str, Any]:
    return {
        "ollama_calls": 0,
        "ollama_json_valid_calls": 0,
        "ollama_json_invalid_calls": 0,
        "prompt_eval_count": 0,
        "prompt_eval_duration_ns": 0,
        "eval_count": 0,
        "eval_duration_ns": 0,
        "gemini_calls": 0,
        "gemini_input_tokens": 0,
        "gemini_output_tokens": 0,
        "escalated_nodes": [],
        "peak_vram_mb": None,
        "models_used": [],
    }


def reset_query_telemetry() -> None:
    """Reset per-query inference telemetry before starting a new query."""
    global _query_telemetry
    with _telem_lock:
        _query_telemetry = _empty_telemetry()


def _ensure_telem() -> dict[str, Any]:
    global _query_telemetry
    if not _query_telemetry:
        _query_telemetry = _empty_telemetry()
    return _query_telemetry


def sample_gpu_vram_mb() -> float | None:
    """Sample current GPU VRAM used (MiB) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0].strip()
        val = float(first_line)
        return round(val, 1)
    except Exception:
        return None


def record_vram_sample(vram_mb: float | None) -> None:
    if vram_mb is None:
        return
    with _telem_lock:
        t = _ensure_telem()
        cur = t["peak_vram_mb"]
        if cur is None or vram_mb > cur:
            t["peak_vram_mb"] = round(vram_mb, 1)


class VRAMSampler:
    """Lightweight background VRAM poller to capture peak GPU memory during inference."""

    def __init__(self, interval_sec: float = 0.4) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb: float | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            v = sample_gpu_vram_mb()
            if v is not None:
                if self.peak_mb is None or v > self.peak_mb:
                    self.peak_mb = v
                record_vram_sample(v)
            self._stop.wait(self._interval)

    def __enter__(self) -> "VRAMSampler":
        v = sample_gpu_vram_mb()
        if v is not None:
            self.peak_mb = v
            record_vram_sample(v)
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def record_ollama_call(
    *,
    prompt_eval_count: int = 0,
    prompt_eval_duration_ns: int = 0,
    eval_count: int = 0,
    eval_duration_ns: int = 0,
    json_valid: bool = True,
    node_name: str | None = None,
    model: str | None = None,
) -> None:
    with _telem_lock:
        t = _ensure_telem()
        t["ollama_calls"] += 1
        if json_valid:
            t["ollama_json_valid_calls"] += 1
        else:
            t["ollama_json_invalid_calls"] += 1
        t["prompt_eval_count"] += max(0, int(prompt_eval_count or 0))
        t["prompt_eval_duration_ns"] += max(0, int(prompt_eval_duration_ns or 0))
        t["eval_count"] += max(0, int(eval_count or 0))
        t["eval_duration_ns"] += max(0, int(eval_duration_ns or 0))
        if model and model not in t["models_used"]:
            t["models_used"].append(model)


def record_gemini_call(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    node_name: str | None = None,
    model: str | None = None,
) -> None:
    with _telem_lock:
        t = _ensure_telem()
        t["gemini_calls"] += 1
        t["gemini_input_tokens"] += max(0, int(input_tokens or 0))
        t["gemini_output_tokens"] += max(0, int(output_tokens or 0))
        if node_name and node_name not in t["escalated_nodes"]:
            t["escalated_nodes"].append(node_name)
        if model and model not in t["models_used"]:
            t["models_used"].append(model)


def get_query_telemetry() -> dict[str, Any]:
    """Return a snapshot of accumulated per-query inference telemetry."""
    with _telem_lock:
        t = dict(_ensure_telem())
        t["escalated_nodes"] = list(t["escalated_nodes"])
        t["models_used"] = list(t["models_used"])

    p_dur_s = t["prompt_eval_duration_ns"] / 1e9 if t["prompt_eval_duration_ns"] > 0 else 0.0
    e_dur_s = t["eval_duration_ns"] / 1e9 if t["eval_duration_ns"] > 0 else 0.0
    prefill_tps = round(t["prompt_eval_count"] / p_dur_s, 2) if p_dur_s > 0 else None
    decode_tps = round(t["eval_count"] / e_dur_s, 2) if e_dur_s > 0 else None
    json_valid: bool | None = (
        (t["ollama_json_invalid_calls"] == 0) if t["ollama_calls"] > 0 else None
    )

    return {
        "prefill_tok_per_s": prefill_tps,
        "decode_tok_per_s": decode_tps,
        "json_valid": json_valid,
        "peak_vram_mb": t["peak_vram_mb"],
        "ollama_calls": t["ollama_calls"],
        "ollama_json_valid_calls": t["ollama_json_valid_calls"],
        "ollama_json_invalid_calls": t["ollama_json_invalid_calls"],
        "prompt_eval_count": t["prompt_eval_count"],
        "eval_count": t["eval_count"],
        "prompt_eval_duration_s": round(p_dur_s, 4),
        "eval_duration_s": round(e_dur_s, 4),
        "gemini_calls": t["gemini_calls"],
        "gemini_input_tokens": t["gemini_input_tokens"],
        "gemini_output_tokens": t["gemini_output_tokens"],
        "escalated_nodes": t["escalated_nodes"],
        "models_used": t["models_used"],
    }


def reset_rate_limit_wait_ms() -> None:
    global _rate_limit_wait_ms_total
    with _sleep_lock:
        _rate_limit_wait_ms_total = 0.0


def get_rate_limit_wait_ms() -> float:
    with _sleep_lock:
        return round(_rate_limit_wait_ms_total, 2)


def _record_wait(wait_ms: float) -> None:
    global _rate_limit_wait_ms_total
    with _sleep_lock:
        _rate_limit_wait_ms_total += wait_ms


@lru_cache(maxsize=4)
def _get_gemini_rate_limiter(rpm_limit: int) -> Any | None:
    """Shared client-side token bucket measuring exact wait time to keep Gemini under free-tier RPM."""
    try:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        class _TrackingRateLimiter(InMemoryRateLimiter):
            def acquire(self, *, blocking: bool = True) -> bool:
                t0 = time.perf_counter()
                ok = super().acquire(blocking=blocking)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms > 5.0:
                    _record_wait(elapsed_ms)
                return ok

            async def aacquire(self, *, blocking: bool = True) -> bool:
                t0 = time.perf_counter()
                ok = await super().aacquire(blocking=blocking)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms > 5.0:
                    _record_wait(elapsed_ms)
                return ok

        rps = max(0.05, rpm_limit / 60.0)
        return _TrackingRateLimiter(
            requests_per_second=rps,
            check_every_n_seconds=0.2,
            max_bucket_size=2,
        )
    except Exception:
        return None


def get_chat_model(
    tier: Literal["primary", "fast"] = "primary",
    provider: Literal["gemini", "ollama", "hybrid_router"] | None = None,
    temperature: float = 0.0,
    settings: Settings | None = None,
    format_schema: dict[str, Any] | str | None = None,
    ollama_model_override: str | None = None,
) -> BaseChatModel:
    """Return a LangChain chat model for either Gemini or local Ollama.

    When `format_schema` is passed for Ollama, it is forwarded directly to Ollama's
    native `format` parameter for GBNF grammar-constrained decoding in llama.cpp.
    """
    cfg = settings or get_settings()
    active = provider or cfg.llm_provider

    if active == "ollama":
        kwargs: dict[str, Any] = {
            "model": ollama_model_override or cfg.ollama_model,
            "base_url": cfg.ollama_base_url,
            "temperature": temperature,
            "num_ctx": 4096,
            "num_predict": 512,
            "repeat_penalty": 1.15,
            "keep_alive": "10m",
            "client_kwargs": {"timeout": 240.0},
        }
        if format_schema is not None:
            kwargs["format"] = format_schema
        return ChatOllama(**kwargs)

    if not cfg.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to .env or switch LLM_PROVIDER=ollama."
        )
    model_name = cfg.effective_gemini_model(tier)
    limiter = _get_gemini_rate_limiter(cfg.gemini_rpm_limit)
    kwargs = {
        "model": model_name,
        "google_api_key": cfg.gemini_api_key,
        "temperature": temperature,
        "max_retries": 4,
        "timeout": 45.0,
    }
    if limiter is not None:
        kwargs["rate_limiter"] = limiter
    return ChatGoogleGenerativeAI(**kwargs)


def _extract_json_object(text: str) -> str | None:
    """Best-effort extraction of the outermost JSON object for fallback diagnostics."""
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return None


def invoke_structured(
    schema: type[T],
    messages: list[Any],
    *,
    tier: Literal["primary", "fast"] = "primary",
    provider: Literal["gemini", "ollama"] = "gemini",
    temperature: float = 0.0,
    node_name: str | None = None,
    ollama_model_override: str | None = None,
    settings: Settings | None = None,
) -> T:
    """Invoke LLM with native structured output and record inference telemetry.

    - For `ollama`: passes `schema.model_json_schema()` directly to Ollama's native
      `format` parameter (GBNF grammar-constrained decoding in llama.cpp) and logs
      `prefill_tok_per_s`, `decode_tok_per_s`, and attempt-1 `json_valid`.
    - For `gemini`: uses `with_structured_output(schema, include_raw=True)` and logs
      exact input/output token counts from `usage_metadata`.
    """
    cfg = settings or get_settings()

    if provider == "ollama":
        model_name = ollama_model_override or cfg.ollama_model
        json_schema = schema.model_json_schema()
        llm = get_chat_model(
            tier=tier,
            provider="ollama",
            temperature=temperature,
            settings=cfg,
            format_schema=json_schema,
            ollama_model_override=model_name,
        )
        raw_msg = llm.invoke(messages)
        meta = getattr(raw_msg, "response_metadata", None) or {}
        p_cnt = int(meta.get("prompt_eval_count") or 0)
        p_dur = int(meta.get("prompt_eval_duration") or 0)
        e_cnt = int(meta.get("eval_count") or 0)
        e_dur = int(meta.get("eval_duration") or 0)

        content = raw_msg.content if isinstance(raw_msg.content, str) else json.dumps(raw_msg.content)
        try:
            parsed = schema.model_validate_json(content)
            record_ollama_call(
                prompt_eval_count=p_cnt,
                prompt_eval_duration_ns=p_dur,
                eval_count=e_cnt,
                eval_duration_ns=e_dur,
                json_valid=True,
                node_name=node_name,
                model=model_name,
            )
            return parsed
        except Exception as exc:
            record_ollama_call(
                prompt_eval_count=p_cnt,
                prompt_eval_duration_ns=p_dur,
                eval_count=e_cnt,
                eval_duration_ns=e_dur,
                json_valid=False,
                node_name=node_name,
                model=model_name,
            )
            # Single lightweight slice recovery (still counted as json_valid=False!)
            sliced = _extract_json_object(content)
            if sliced and sliced != content:
                try:
                    return schema.model_validate_json(sliced)
                except Exception:
                    pass
            logger.warning(
                "Ollama GBNF structured parse failed [%s | %s]: %s (raw_len=%d, eval_count=%d)",
                model_name,
                node_name or "unknown",
                exc,
                len(content),
                e_cnt,
            )
            raise

    # Gemini path with exact token telemetry
    model_name = cfg.effective_gemini_model(tier)
    llm = get_chat_model(tier=tier, provider="gemini", temperature=temperature, settings=cfg)
    structured = llm.with_structured_output(schema, include_raw=True)
    result = structured.invoke(messages)
    raw_msg = result.get("raw") if isinstance(result, dict) else None
    parsed_obj = result.get("parsed") if isinstance(result, dict) else result
    parsing_error = result.get("parsing_error") if isinstance(result, dict) else None

    usage = getattr(raw_msg, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    record_gemini_call(
        input_tokens=in_tok,
        output_tokens=out_tok,
        node_name=node_name,
        model=model_name,
    )

    if parsing_error is not None or not isinstance(parsed_obj, schema):
        raise ValueError(f"Gemini structured parse error ({node_name}): {parsing_error or type(parsed_obj)}")
    return parsed_obj


def get_langfuse_handler(
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    settings: Settings | None = None,
) -> Any | None:
    """Return a Langfuse CallbackHandler when keys are configured, else None (graceful no-op)."""
    cfg = settings or get_settings()
    if not cfg.langfuse_enabled:
        return None

    # Support both langfuse>=3 (langfuse.langchain) and langfuse v2 (langfuse.callback)
    try:
        from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]

        import os

        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", cfg.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", cfg.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_HOST", cfg.langfuse_host)
        os.environ.setdefault("LANGFUSE_BASE_URL", cfg.langfuse_host)
        return CallbackHandler()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("Langfuse v3 CallbackHandler init failed: %s", exc)

    try:
        from langfuse.callback import CallbackHandler as LegacyHandler  # type: ignore[import-not-found]

        return LegacyHandler(
            public_key=cfg.langfuse_public_key,
            secret_key=cfg.langfuse_secret_key,
            host=cfg.langfuse_host,
            session_id=session_id,
            user_id=user_id,
            tags=tags or ["doc-sql-agent"],
        )
    except Exception as exc:
        logger.warning("Langfuse CallbackHandler unavailable (%s); continuing without tracing.", exc)
        return None
