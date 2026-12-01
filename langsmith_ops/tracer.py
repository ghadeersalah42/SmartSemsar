"""
R4.4.1 End-to-End Single Session Tracer, Stage/Config Tagging, & PII Masking
- Covers speech, every LangGraph node, every tool call, and every model fallback.
- Tags every step with: stage, prompt_version, model, and config_version.
- Masks PII (phones, names) via backend.guardrails.pii.mask_pii before logging/sending.
- Supports reconstructing a full session from audio upload to Telegram report by session_id alone.
"""

import time
import uuid
import json
import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Any, Optional, Callable, List

from .compat import traceable
from .config import TRACES_DIR

_current_session: ContextVar[Optional["SessionTraceContext"]] = ContextVar("_current_session", default=None)

USD_TO_EGP = 50.0
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "gemini-flash-latest": {"input": 0.10, "output": 0.40},
    "gemini-3.8-flash": {"input": 0.10, "output": 0.40},
    "gemini-flash-lite-latest": {"input": 0.075, "output": 0.30},
    "whisper-large-v3": {"input": 0.02, "output": 0.02},
    "large-v3-turbo": {"input": 0.0, "output": 0.0},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "qwen2.5": {"input": 0.0, "output": 0.0},
    "rule_based": {"input": 0.0, "output": 0.0},
}


def _safe_mask(text: Any) -> Any:
    if text is None:
        return None
    if isinstance(text, str):
        try:
            from backend.guardrails.pii import mask_pii
            return mask_pii(text)
        except Exception:
            return text
    if isinstance(text, dict):
        return {k: _safe_mask(v) for k, v in text.items()}
    if isinstance(text, list):
        return [_safe_mask(v) for v in text]
    return text


def _get_config_version() -> str:
    try:
        from backend.ai_config import config_version
        return config_version()
    except Exception:
        return "1.7.1+local"


def compute_cost_egp(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Computes exact stage/session cost in EGP from real token counts (1 USD = 50 EGP)."""
    clean_model = str(model_name).replace("groq/", "").replace("gemini/", "").replace("ollama/", "")
    pricing = MODEL_PRICING_USD_PER_1M.get(clean_model, {"input": 0.15, "output": 0.60})
    usd_cost = (input_tokens / 1_000_000.0) * pricing["input"] + (output_tokens / 1_000_000.0) * pricing["output"]
    return round(usd_cost * USD_TO_EGP, 6)


class SessionTraceContext:
    """Groups all stages (speech, nodes, tools, fallbacks) of one session under a single parent trace."""

    def __init__(self, session_id: str, user_query: str = ""):
        self.session_id = session_id
        self.trace_id = str(uuid.uuid4())
        self.user_query = _safe_mask(user_query) or ""
        self.config_version = _get_config_version()
        self.start_time = time.perf_counter()
        self.stages: List[Dict[str, Any]] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_egp = 0.0
        self.fallback_count = 0
        self.guardrail_blocked = False
        self.clarification_asked = False
        self.ended_in_error = False

    def record_stage(
        self,
        stage_name: str,
        prompt_version: str,
        model_answered: str,
        latency_ms: float,
        ttft_ms: Optional[float] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        status: str = "SUCCESS",
        error: Optional[str] = None,
        step_type: str = "node",
        fallback_used: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cost_egp = compute_cost_egp(model_answered, input_tokens, output_tokens)
        if fallback_used:
            self.fallback_count += 1
        if status == "ERROR":
            self.ended_in_error = True
        if stage_name == "input_guard" and metadata and metadata.get("blocked"):
            self.guardrail_blocked = True
        if metadata and metadata.get("clarification"):
            self.clarification_asked = True

        span = {
            "span_id": str(uuid.uuid4())[:8],
            "parent_trace_id": self.trace_id,
            "session_id": self.session_id,
            "stage": stage_name,
            "stage_name": stage_name,
            "step_type": step_type,  # speech | node | tool | fallback
            "prompt_version": prompt_version,
            "model": model_answered,
            "model_answered": model_answered,
            "config_version": self.config_version,
            "fallback_used": fallback_used,
            "latency_ms": round(latency_ms, 2),
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_egp": cost_egp,
            "status": status,
            "error": _safe_mask(error),
            "metadata": _safe_mask(metadata or {}),
            "tags": [stage_name, prompt_version, model_answered, f"cfg:{self.config_version}"],
        }
        self.stages.append(span)
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_egp = round(self.total_cost_egp + cost_egp, 6)
        return span

    def finalize(self) -> Dict[str, Any]:
        total_wall_ms = round((time.perf_counter() - self.start_time) * 1000.0, 2)
        total_stage_ms = round(sum(s["latency_ms"] for s in self.stages), 2) if self.stages else total_wall_ms

        session_record = {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "name": "smart_semsar_full_session",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_version": self.config_version,
            "user_query": _safe_mask(self.user_query)[:200],
            "total_wall_ms": total_wall_ms,
            "total_stage_ms": total_stage_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_egp": round(self.total_cost_egp, 6),
            "fallback_count": self.fallback_count,
            "guardrail_blocked": self.guardrail_blocked,
            "clarification_asked": self.clarification_asked,
            "ended_in_error": self.ended_in_error,
            "stages_count": len(self.stages),
            "stages": self.stages,
        }
        try:
            with open(TRACES_DIR / "session_traces.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(session_record, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return session_record


@contextmanager
def trace_full_session(session_id: str, user_query: str = ""):
    """Context manager wrapping an entire end-to-end session as a single LangSmith trace."""
    ctx = SessionTraceContext(session_id=session_id, user_query=user_query)
    token = _current_session.set(ctx)

    @traceable(
        name="smart_semsar_full_session",
        metadata={
            "session_id": session_id,
            "trace_scope": "full_session",
            "config_version": ctx.config_version,
        },
        tags=["full_session", session_id, f"cfg:{ctx.config_version}"],
    )
    def _run_session():
        return ctx

    try:
        _run_session()
        yield ctx
    finally:
        ctx.finalize()
        _current_session.reset(token)


def get_active_session() -> Optional[SessionTraceContext]:
    return _current_session.get()


def follow_session_by_id(session_id: str) -> Optional[Dict[str, Any]]:
    """Reconstructs one full session (audio upload -> Telegram report) by session_id alone (R4.1)."""
    path = TRACES_DIR / "session_traces.jsonl"
    if not path.exists():
        return None
    matched = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("session_id") == session_id:
                    matched = rec
            except Exception:
                continue
    return matched


def langsmith_trace(
    agent_name: str,
    prompt_version: str = "v1.0.0",
    default_model: str = "openai/gpt-oss-20b",
    stage_name: Optional[str] = None,
    step_type: str = "node",
):
    """
    Decorator instrumenting any speech, node, tool, or fallback step for LangSmith.
    Tags every step with: stage, prompt_version, model, and config_version.
    """
    resolved_stage = stage_name or agent_name

    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            model_used = kwargs.get("actual_model") or kwargs.get("model_name", default_model)
            version_used = kwargs.get("prompt_version", prompt_version)
            cfg_ver = _get_config_version()

            meta = {
                "agent_name": agent_name,
                "stage": resolved_stage,
                "stage_name": resolved_stage,
                "step_type": step_type,
                "prompt_version": version_used,
                "model_name": model_used,
                "config_version": cfg_ver,
            }
            active = get_active_session()
            if active:
                meta["parent_trace_id"] = active.trace_id
                meta["session_id"] = active.session_id

            tags_list = [resolved_stage, version_used, model_used, f"cfg:{cfg_ver}"]

            traced_func = traceable(
                name=f"{resolved_stage}_execution",
                metadata=meta,
                tags=tags_list,
            )(func)

            status = "SUCCESS"
            err_msg = None
            fallback_used = False
            extra_meta: Dict[str, Any] = {}
            try:
                res = traced_func(*args, **kwargs)
                if isinstance(res, dict):
                    model_used = res.get("_actual_model", model_used)
                    in_tok = int(res.get("_input_tokens", 0))
                    out_tok = int(res.get("_output_tokens", 0))
                    ttft_ms = res.get("_ttft_ms")
                    fallback_used = bool(res.get("_fallback_used", False))
                    if res.get("blocked"):
                        extra_meta["blocked"] = True
                    if res.get("clarification"):
                        extra_meta["clarification"] = True
                else:
                    in_tok, out_tok, ttft_ms = 0, 0, None
                return res
            except Exception as exc:
                status = "ERROR"
                err_msg = str(exc)
                in_tok, out_tok, ttft_ms = 0, 0, None
                raise
            finally:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if active:
                    active.record_stage(
                        stage_name=resolved_stage,
                        prompt_version=version_used,
                        model_answered=model_used,
                        latency_ms=latency_ms,
                        ttft_ms=ttft_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        status=status,
                        error=err_msg,
                        step_type=step_type,
                        fallback_used=fallback_used,
                        metadata=extra_meta,
                    )

        return wrapper

    return decorator


def build_langchain_config(
    agent_name: str,
    prompt_version: str = "v1.0.0",
    model_name: str = "openai/gpt-oss-20b",
    stage_name: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Constructs LangChain RunnableConfig with stage, prompt_version, model, and config_version."""
    resolved_stage = stage_name or agent_name
    cfg_ver = _get_config_version()
    return {
        "metadata": {
            "agent_name": agent_name,
            "stage": resolved_stage,
            "stage_name": resolved_stage,
            "prompt_version": prompt_version,
            "model_name": model_name,
            "config_version": cfg_ver,
            "session_id": session_id or "default_session",
        },
        "tags": [resolved_stage, prompt_version, model_name, f"cfg:{cfg_ver}"],
    }
