from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Type, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.schema.state import (
    CustomerRequirements,
    FurnitureState,
    ModelState,
    PropertyItem,
    update_profile_reducer,
)

logger = logging.getLogger("smart_semsar.contracts")
tool_logger = logging.getLogger("smart_semsar.tools")

T = TypeVar("T")

DEFAULT_RECURSION_LIMIT = 25
DEFAULT_MAX_REPAIR_ROUNDS = 3
DEFAULT_LLM_TIMEOUT_SEC = 25.0
DEFAULT_TOOL_TIMEOUT_SEC = 20.0
DEFAULT_READ_RETRY_ATTEMPTS = 3
DEFAULT_READ_BACKOFF_BASE_SEC = 0.5

SAFE_ARABIC_CONTRACT_REPLY = (
    "حصلت مشكلة أثناء معالجة الطلب بشكل آمن، وتم تسجيل التفاصيل. "
    "ممكن تعيد المحاولة أو توضّح طلبك تاني؟"
)


def retry_read_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_READ_RETRY_ATTEMPTS,
    base_delay: float = DEFAULT_READ_BACKOFF_BASE_SEC,
    max_delay: float = 4.0,
    operation_name: str = "read_op",
) -> T:
    """Retry with exponential backoff for READ operations only."""
    attempts = max(1, int(max_attempts))
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                break
            sleep_for = min(max_delay, base_delay * (2 ** (attempt - 1)))
            logger.warning(
                "[READ RETRY] op=%s attempt=%d/%d failed (%s), sleeping %.2fs",
                operation_name,
                attempt,
                attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
    assert last_exc is not None
    raise last_exc


class GraphStateModel(BaseModel):
    """Pydantic shared state for Smart Semsar LangGraph."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    session_id: str = "default_session"

    # Inputs
    user_input_type: Optional[str] = None
    user_req_audio_path: Optional[str] = None
    user_req_text: Optional[str] = None
    user_query: Optional[str] = None
    uploaded_sketch_path: Optional[str] = None

    # Intents & stage
    macro_intent: Optional[str] = None
    micro_intent: Optional[str] = None
    current_stage: Optional[str] = None
    intent_confidence: Optional[float] = None

    # Profile
    customer_reqs: Optional[CustomerRequirements] = None
    svg_data: Optional[str] = None

    # Matching
    top_properties: Optional[List[PropertyItem]] = None
    used_fallback: Optional[bool] = None
    total_found: Optional[int] = None
    available_deal_types: Optional[List[str]] = None
    selected_property_id: Optional[str] = None
    selected_property: Optional[PropertyItem] = None

    # 3D & Furniture
    model_state: ModelState = Field(default_factory=ModelState)
    furniture_state: FurnitureState = Field(default_factory=FurnitureState)
    custom_sketch_path: Optional[str] = None
    matching_status: Optional[str] = None

    # Actions & output
    telegram_chat_id: Optional[str] = None
    booking_data: Optional[Dict[str, Any]] = None
    telegram_report_sent: bool = False
    agent_response: Optional[str] = None

    # Bounded execution & contract violations
    step_count: int = 0
    repair_rounds: Dict[str, int] = Field(default_factory=dict)
    error_message: Optional[str] = None
    next_step: Optional[str] = None
    contract_violations: List[Dict[str, Any]] = Field(default_factory=list)


# ---------- Tool contracts & least privilege (allowlist per node) ----------
@dataclass(frozen=True)
class ToolContract:
    name: str
    handler: Callable[..., Any]
    input_model: Optional[Type[BaseModel]] = None
    output_model: Optional[Type[BaseModel]] = None
    timeout_sec: float = DEFAULT_TOOL_TIMEOUT_SEC
    read_only: bool = True
    description: str = ""


class ToolResult(BaseModel):
    ok: bool
    tool_name: str
    node_name: str
    data: Any = None
    error: Optional[str] = None
    refused: bool = False
    violation: Optional[Dict[str, Any]] = None


class ToolRegistry:
    """Central registry enforcing per-node tool allowlists and input/output schemas."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolContract] = {}
        self._node_allowlists: Dict[str, Set[str]] = {}

    def register(self, contract: ToolContract) -> None:
        self._tools[contract.name] = contract

    def set_allowlist(self, node_name: str, allowed_tools: Set[str]) -> None:
        self._node_allowlists[node_name] = set(allowed_tools)

    def get_allowlist(self, node_name: str) -> Set[str]:
        return set(self._node_allowlists.get(node_name, set()))

    def invoke(
        self,
        node_name: str,
        tool_name: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        on_violation: Optional[Callable[[Dict[str, Any]], None]] = None,
        **kwargs: Any,
    ) -> ToolResult:
        allowlist = self._node_allowlists.get(node_name, set())
        if tool_name not in allowlist:
            violation = {
                "node": node_name,
                "tool": tool_name,
                "type": "tool_not_in_allowlist",
                "detail": (
                    f"Node '{node_name}' is not allowed to call tool '{tool_name}'. "
                    f"Allowed: {sorted(allowlist)}"
                ),
            }
            tool_logger.warning(
                "[TOOL ALLOWLIST REFUSED] node=%s tool=%s allowed=%s",
                node_name,
                tool_name,
                sorted(allowlist),
            )
            if on_violation:
                on_violation(violation)
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                node_name=node_name,
                error=violation["detail"],
                refused=True,
                violation=violation,
            )

        contract = self._tools.get(tool_name)
        if contract is None:
            err = f"Tool '{tool_name}' is not registered in ToolRegistry."
            tool_logger.error("[TOOL MISSING] node=%s tool=%s detail=%s", node_name, tool_name, err)
            return ToolResult(ok=False, tool_name=tool_name, node_name=node_name, error=err)

        raw_input = dict(payload or {})
        raw_input.update(kwargs)

        try:
            if contract.input_model is not None:
                validated_in = contract.input_model.model_validate(raw_input)
                call_kwargs = validated_in.model_dump()
            else:
                call_kwargs = raw_input

            raw_output = contract.handler(**call_kwargs)

            if contract.output_model is not None:
                validated_out = contract.output_model.model_validate(raw_output)
                final_data = validated_out.model_dump()
            else:
                final_data = raw_output

            return ToolResult(ok=True, tool_name=tool_name, node_name=node_name, data=final_data)
        except ValidationError as exc:
            err = f"Schema validation failed for tool '{tool_name}': {exc}"
            tool_logger.error("[TOOL SCHEMA ERROR] node=%s tool=%s detail=%s", node_name, tool_name, err)
            return ToolResult(ok=False, tool_name=tool_name, node_name=node_name, error=err)
        except Exception as exc:
            err = f"Tool '{tool_name}' execution failed ({type(exc).__name__}): {exc}"
            tool_logger.error("[TOOL EXEC ERROR] node=%s tool=%s detail=%s", node_name, tool_name, err)
            return ToolResult(ok=False, tool_name=tool_name, node_name=node_name, error=err)


tool_registry = ToolRegistry()


# ---------- Node contracts ----------
@dataclass(frozen=True)
class NodeContract:
    node_name: str
    reads: Set[str] = field(default_factory=set)
    writes: Set[str] = field(default_factory=set)
    allowed_tools: Set[str] = field(default_factory=set)
    safe_reply: str = SAFE_ARABIC_CONTRACT_REPLY
    max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS


def _to_state_model(state: Any) -> GraphStateModel:
    if isinstance(state, GraphStateModel):
        return state
    data = dict(state) if isinstance(state, dict) else getattr(state, "__dict__", {})
    return GraphStateModel.model_validate(data)


def _record_violation(
    state_model: GraphStateModel,
    node_name: str,
    violation_type: str,
    detail: str,
    safe_reply: str,
    repair_rounds: Optional[Dict[str, int]] = None,
    step_count: Optional[int] = None,
) -> Dict[str, Any]:
    entry = {
        "node": node_name,
        "type": violation_type,
        "detail": detail,
    }
    logger.error("[CONTRACT VIOLATION] node=%s type=%s detail=%s", node_name, violation_type, detail)
    updated_violations = list(state_model.contract_violations) + [entry]
    out: Dict[str, Any] = {
        "contract_violations": updated_violations,
        "error_message": f"[{node_name}] {violation_type}: {detail}",
        "agent_response": safe_reply,
    }
    if repair_rounds is not None:
        out["repair_rounds"] = repair_rounds
    if step_count is not None:
        out["step_count"] = step_count
    return out


def apply_node_contract(contract: NodeContract):
    """Decorator enforcing read/write field contracts, repair bounds, and Pydantic validation per node."""
    if contract.allowed_tools:
        tool_registry.set_allowlist(contract.node_name, contract.allowed_tools)

    def decorator(node_fn: Callable[[Any], Dict[str, Any]]):
        def wrapped(state: Any) -> Dict[str, Any]:
            node_name = contract.node_name
            try:
                state_model = _to_state_model(state)
            except ValidationError as exc:
                logger.error("[CONTRACT VIOLATION] node=%s type=invalid_state detail=%s", node_name, exc)
                return {
                    "error_message": f"[{node_name}] invalid_state: {exc}",
                    "agent_response": contract.safe_reply,
                }

            next_step_count = int(state_model.step_count or 0) + 1
            current_repairs = dict(state_model.repair_rounds or {})
            node_repairs = int(current_repairs.get(node_name, 0))

            if node_repairs >= contract.max_repair_rounds:
                return _record_violation(
                    state_model,
                    node_name=node_name,
                    violation_type="max_repair_rounds_exceeded",
                    detail=f"Repair rounds ({node_repairs}) reached limit ({contract.max_repair_rounds})",
                    safe_reply=contract.safe_reply,
                    repair_rounds=current_repairs,
                    step_count=next_step_count,
                )

            # 1. Validate readable view passed to the node
            restricted_view: Dict[str, Any] = {}
            for field_name in contract.reads:
                if hasattr(state_model, field_name):
                    restricted_view[field_name] = getattr(state_model, field_name)

            try:
                raw_updates = node_fn(restricted_view)
            except Exception as exc:
                # لو ده LangGraph interrupt، لازم يطلع للـ graph زي ما هو عشان يوقف ويستنى رد العميل
                if exc.__class__.__name__ == "GraphInterrupt":
                    raise
                updated_repairs = {**current_repairs, node_name: node_repairs + 1}
                v_type = (
                    "max_repair_rounds_exceeded"
                    if updated_repairs[node_name] >= contract.max_repair_rounds
                    else "node_execution_error"
                )
                return _record_violation(
                    state_model,
                    node_name=node_name,
                    violation_type=v_type,
                    detail=str(exc),
                    safe_reply=contract.safe_reply,
                    repair_rounds=updated_repairs,
                    step_count=next_step_count,
                )

            if raw_updates is None:
                raw_updates = {}

            if not isinstance(raw_updates, dict):
                updated_repairs = {**current_repairs, node_name: node_repairs + 1}
                return _record_violation(
                    state_model,
                    node_name=node_name,
                    violation_type="invalid_return_type",
                    detail=f"Expected dict, got {type(raw_updates).__name__}",
                    safe_reply=contract.safe_reply,
                    repair_rounds=updated_repairs,
                    step_count=next_step_count,
                )

            # 2. Check allowed write fields
            allowed_writes = set(contract.writes) | {"step_count", "repair_rounds"}
            disallowed = [k for k in raw_updates.keys() if k not in allowed_writes]
            if disallowed:
                return _record_violation(
                    state_model,
                    node_name=node_name,
                    violation_type="disallowed_write",
                    detail=f"Disallowed fields written: {disallowed}",
                    safe_reply=contract.safe_reply,
                    repair_rounds=current_repairs,
                    step_count=next_step_count,
                )

            # 3. Apply partial update and validate resulting Pydantic state
            merged = state_model.model_dump()
            merged["step_count"] = next_step_count
            merged["repair_rounds"] = current_repairs
            for k, v in raw_updates.items():
                if k == "customer_reqs":
                    merged[k] = update_profile_reducer(state_model.customer_reqs, v)
                else:
                    merged[k] = v

            try:
                validated_next = GraphStateModel.model_validate(merged)
            except ValidationError as exc:
                updated_repairs = {**current_repairs, node_name: node_repairs + 1}
                return _record_violation(
                    state_model,
                    node_name=node_name,
                    violation_type="invalid_state_write",
                    detail=str(exc),
                    safe_reply=contract.safe_reply,
                    repair_rounds=updated_repairs,
                    step_count=next_step_count,
                )

            clean_output: Dict[str, Any] = {
                "step_count": validated_next.step_count,
                "repair_rounds": validated_next.repair_rounds,
            }
            for k, v in raw_updates.items():
                if k in ("step_count", "repair_rounds"):
                    continue
                if k == "customer_reqs":
                    clean_output[k] = validated_next.customer_reqs
                else:
                    clean_output[k] = getattr(validated_next, k, v)
            return clean_output

        return wrapped

    return decorator