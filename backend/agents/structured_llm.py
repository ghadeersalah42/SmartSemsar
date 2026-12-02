from __future__ import annotations
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
import json
import logging
import os
from typing import Any, Optional, Type, TypeVar, Union, get_args, get_origin

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableSerializable
from langchain_groq import ChatGroq
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from backend.schema.contracts import DEFAULT_LLM_TIMEOUT_SEC

logger = logging.getLogger("smart_semsar.structured_llm")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

# R4.1.6: set when Groq and Gemini both fail and the safe schema is returned, so the UI can switch to
# degraded mode (notice to the client, filter-only search, booking/report closed) instead of acting on empty output
_models_down = False


def consume_models_down() -> bool:
    """True once after a call fell back to the safe schema because every model failed."""
    global _models_down
    was, _models_down = _models_down, False
    return was

from backend.ai_config import model, model_default, prompt

def _is_transient_or_503(exc: Exception) -> bool:
    txt = f"{type(exc).__name__}: {exc}".lower()
    return any(
        k in txt
        for k in (
            "503",
            "service unavailable",
            "unavailable",
            "overloaded",
            "timeout",
            "timed out",
            "connection",
            "rate limit",
            "429",
        )
    )


def _to_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, BaseMessage):      # a model reply (e.g. Gemini): parse its text, not the message object
        raw = raw.content
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    if isinstance(raw, dict):
        return raw

    text = getattr(raw, "content", raw)
    if isinstance(text, list):
        text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)

    s = str(text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Invalid JSON output")

    parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed


def _default_for_annotation(ann: Any) -> Any:
    origin = get_origin(ann)
    if origin is Union:
        non_none = [a for a in get_args(ann) if a is not type(None)]
        if len(non_none) == 1:
            return _default_for_annotation(non_none[0])
        return None
    if ann is str:
        return ""
    if ann is int:
        return 0
    if ann is float:
        return 0.0
    if ann is bool:
        return False
    if origin is list or ann is list:
        return []
    if origin is dict or ann is dict:
        return {}
    return None


def _safe_fallback(schema: Type[SchemaT]) -> SchemaT:
    defaults: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        if field.default is not PydanticUndefined and field.default is not None:
            defaults[name] = field.default
        elif field.default_factory is not PydanticUndefined and field.default_factory is not None:
            defaults[name] = field.default_factory()
        else:
            defaults[name] = _default_for_annotation(field.annotation)
    return schema.model_construct(**defaults)


class ValidatedStructuredLLM(RunnableSerializable[Any, SchemaT]):
    schema: Type[SchemaT]
    model_name: str = model_default("orchestrator")             # config/ai_config.yaml
    gemini_model_name: str = model("orchestrator_backup")       # R4.1.6 backup when Groq is down
    timeout: float = DEFAULT_LLM_TIMEOUT_SEC
    _llm: Any = None
    _backup_llm: Any = None

    def model_post_init(self, __context: Any) -> None:
        if self._llm is None and os.getenv("GROQ_API_KEY"):
            try:
                self._llm = ChatGroq(model_name=self.model_name, temperature=0, timeout=self.timeout)
            except TypeError:
                self._llm = ChatGroq(model_name=self.model_name, temperature=0)

        if self._backup_llm is None and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                self._backup_llm = ChatGoogleGenerativeAI(
                    model=self.gemini_model_name,
                    google_api_key=api_key,
                    temperature=0,
                    request_timeout=self.timeout,   # a busy (503) model must not hang the session
                    retries=0,
                )
            except Exception as exc:
                logger.warning("Could not initialize Gemini backup LLM: %s", type(exc).__name__)

    def _prompt_text(self, inp: Any) -> str:
        if hasattr(inp, "to_string"):
            return inp.to_string()
        if isinstance(inp, dict):
            return json.dumps(inp, ensure_ascii=False)
        return str(inp)

    def _validate(self, raw: Any) -> SchemaT:
        if isinstance(raw, self.schema):
            return raw
        return self.schema.model_validate(_to_json_dict(raw))

    def _call_groq(self, prompt_text: str) -> Any:
        if self._llm is None:
            raise RuntimeError("Groq LLM unavailable or GROQ_API_KEY missing")
        tools = self._llm.with_structured_output(self.schema)
        json_mode = self._llm.with_structured_output(self.schema, method="json_schema")
        return tools.with_fallbacks([json_mode, tools]).invoke(prompt_text)

    def _call_gemini(self, prompt_text: str) -> Any:
        if self._backup_llm is None:
            raise RuntimeError("Gemini backup LLM unavailable")
        schema_json = json.dumps(self.schema.model_json_schema(), ensure_ascii=False)
        msgs = [
            SystemMessage(content=prompt("structured_backup") + "\nJSON schema:\n" + schema_json),   # config/ai_config.yaml
            HumanMessage(content=prompt_text),
        ]
        return self._backup_llm.invoke(msgs)

    def _repair_once(self, call_fn: Any, bad_out: Any, err: Exception) -> SchemaT:
        fields = {k: str(v.annotation) for k, v in self.schema.model_fields.items()}
        msgs = [
            SystemMessage(content=prompt("structured_repair")),   # config/ai_config.yaml
            HumanMessage(content=f"Schema: {fields}\nError: {err}\nOutput: {str(bad_out)[:1000]}"),
        ]
        if call_fn == self._call_groq and self._llm is not None:
            repaired = self._llm.invoke(msgs)
        elif call_fn == self._call_gemini and self._backup_llm is not None:
            repaired = self._backup_llm.invoke(msgs)
        else:
            raise RuntimeError("No LLM available for repair")
        return self._validate(repaired)

    def _invoke_provider(self, call_fn: Any, prompt_text: str) -> SchemaT:
        last_out: Any = None
        try:
            last_out = call_fn(prompt_text)
            return self._validate(last_out)
        except Exception as first_err:
            logger.warning("Provider call failed (%s), trying 1 repair...", type(first_err).__name__)
            return self._repair_once(call_fn, last_out, first_err)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> SchemaT:
        prompt_text = self._prompt_text(input)
        # R4.3.6: routing / intent never need a phone number or email, and they never belong in a reply,
        # so they are masked before the prompt leaves for Groq / Gemini (names stay: the reply may greet the client)
        from backend.guardrails.pii import mask_contacts
        prompt_text = mask_contacts(prompt_text)

        from backend.live_alerts import record_call   # R4.4.3 live alerts
        stage = self.schema.__name__

        # 1) Primary: Groq
        try:
            out = self._invoke_provider(self._call_groq, prompt_text)
            record_call(stage, "primary")
            return out
        except Exception as groq_err:
            logger.warning("Groq failed (%s); trying Gemini backup...", type(groq_err).__name__)

        # 2) Backup: Gemini (handles 503 / unavailable / errors)
        try:
            out = self._invoke_provider(self._call_gemini, prompt_text)
            record_call(stage, "backup")
            return out
        except Exception as gem_err:
            logger.warning(
                "Gemini backup failed (503_or_transient=%s, err=%s); falling back to safe schema.",
                _is_transient_or_503(gem_err),
                type(gem_err).__name__,
            )

        # 3) Safe fallback without crash or stack trace
        global _models_down
        _models_down = True
        record_call(stage, "failed")
        return _safe_fallback(self.schema)


def structured_llm(schema: Type[SchemaT], model_name: str | None = None,
                   timeout: float = DEFAULT_LLM_TIMEOUT_SEC) -> ValidatedStructuredLLM[SchemaT]:
    return ValidatedStructuredLLM(schema=schema, model_name=model_name or model("orchestrator"), timeout=timeout)
