"""Structured output من Groq مع fallback.

gpt-oss-20b على Groq أحياناً بيرجع رد فاضي بدل الـ tool call، فـ Groq بيرمي:
    Error code: 400 - tool_use_failed ("Tool choice is required, but model did not call a tool")
فلو الطريقة العادية (function calling) وقعت، بنطلب نفس الـ schema بطريقة json_schema (من غير tools)،
ولو دي كمان وقعت بنجرب function calling مرة كمان.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional, Type, TypeVar, Union, get_args, get_origin
from pydantic_core import PydanticUndefined
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableSerializable
from langchain_groq import ChatGroq
from pydantic import BaseModel

logger = logging.getLogger("smart_semsar.structured_llm")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

from backend.ai_config import model, model_default, prompt

def _to_json_dict(raw: Any) -> dict[str, Any]:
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

from backend.schema.contracts import DEFAULT_LLM_TIMEOUT_SEC

class ValidatedStructuredLLM(RunnableSerializable[Any, SchemaT]):
    schema: Type[SchemaT]
    model_name: str = model_default("orchestrator")   # config/ai_config.yaml
    timeout: float = DEFAULT_LLM_TIMEOUT_SEC
    _llm: Any = None

    def model_post_init(self, __context: Any) -> None:
        if self._llm is None:
            try:
                self._llm = ChatGroq(model_name=self.model_name, temperature=0, timeout=self.timeout)
            except TypeError:
                self._llm = ChatGroq(model_name=self.model_name, temperature=0)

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

    def _call_model(self, prompt_text: str) -> Any:
        # نفس fallback الـ Groq الأساسي لو tool_use_failed حصل
        tools = self._llm.with_structured_output(self.schema)
        json_mode = self._llm.with_structured_output(self.schema, method="json_schema")
        return tools.with_fallbacks([json_mode, tools]).invoke(prompt_text)

    def _repair_once(self, bad_out: Any, err: Exception) -> SchemaT:
        fields = {k: str(v.annotation) for k, v in self.schema.model_fields.items()}
        msgs = [
            SystemMessage(content=prompt("structured_repair")),   # config/ai_config.yaml
            HumanMessage(content=f"Schema: {fields}\nError: {err}\nOutput: {str(bad_out)[:1000]}"),
        ]
        repaired = self._llm.invoke(msgs)
        return self._validate(repaired)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> SchemaT:
        prompt_text = self._prompt_text(input)
        last_out: Any = None
        try:
            last_out = self._call_model(prompt_text)
            return self._validate(last_out)
        except Exception as first_err:
            logger.warning("Structured output failed (%s), trying 1 repair...", first_err)
            try:
                return self._repair_once(last_out, first_err)
            except Exception as repair_err:
                logger.error("Repair failed (%s), using safe fallback.", repair_err)
                return _safe_fallback(self.schema)


def structured_llm(schema: Type[SchemaT], model_name: str | None = None,
                   timeout: float = DEFAULT_LLM_TIMEOUT_SEC) -> ValidatedStructuredLLM[SchemaT]:
    return ValidatedStructuredLLM(schema=schema, model_name=model_name or model("orchestrator"), timeout=timeout)
