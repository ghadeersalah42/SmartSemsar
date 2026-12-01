from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.schema.contracts import (
    NodeContract,
    ToolContract,
    apply_node_contract,
    tool_registry,
)
from backend.schema.state import CustomerRequirements
from backend.agents.input_guard_node import input_guard_node
from backend.agents.input_node import input_node
from backend.agents.routing_node import supervisor_router_node, routing_node
from backend.agents.intent_detector import detect_intent_node
from backend.agents.matching_node import match_properties_node, select_property_node
from backend.agents.final_report_node import telegram_report_node
from backend.agents.sketch_2D_to_svg_node import sketch_to_svg_node
from backend.agents.staging_3d_node import staging_3d_node
from backend.agents.furniture_node import furniture_node


# ---------- Tool Input / Output Schemas ----------
class ExtractRequirementsInput(BaseModel):
    call_transcript: Optional[str] = None
    raw_text: Optional[str] = None


class SearchPropertiesInput(BaseModel):
    location: str = "All locations"
    property_type: str = "All types"
    max_price: Optional[float] = Field(default=None, ge=0)
    min_bedrooms: int = Field(default=0, ge=0)


class SearchPropertiesOutput(BaseModel):
    properties: List[Dict[str, Any]] = Field(default_factory=list)


class CalculateInstallmentsInput(BaseModel):
    property_price: float = Field(..., gt=0)
    down_payment_percent: float = Field(default=20.0, ge=0, le=100)
    years: int = Field(default=5, gt=0, le=50)
    annual_interest_rate: float = Field(default=0.0, ge=0, le=200)


class ExportGlbInput(BaseModel):
    plan_path: str
    out_glb: str


class ExportGlbOutput(BaseModel):
    glb_path: str


class AnalyzePhotoInput(BaseModel):
    image_path: str


class StagePlanInput(BaseModel):
    plan_path: str
    style: Optional[str] = None
    preferences: Optional[Dict[str, Any]] = None
    planner: str = "rules"
    custom_pieces: Optional[List[Dict[str, Any]]] = None
    seed: int = 42


class BuildWalkthroughInput(BaseModel):
    plan_path: str
    out_html: str
    glb_path: Optional[str] = None
    listing: Optional[Dict[str, Any]] = None
    standalone: bool = True
    staging: Optional[Any] = None


class BuildWalkthroughOutput(BaseModel):
    walkthrough_path: str


class SendTelegramReportInput(BaseModel):
    chat_id: str | int
    property_info: Dict[str, Any]
    customer_name: str = "Valued Customer"
    installment_plan: Optional[Dict[str, Any]] = None
    booking_data: Optional[Dict[str, Any]] = None


class SendTelegramReportOutput(BaseModel):
    success: bool
    message_id: Any = None
    error: Optional[str] = None


def register_default_tools() -> None:
    """Register project tools with their input/output schemas."""
    try:
        from backend.services.user_input_text import extract_requirements

        tool_registry.register(
            ToolContract(
                name="extract_requirements",
                handler=extract_requirements,
                input_model=ExtractRequirementsInput,
                output_model=CustomerRequirements,
                read_only=True,
                description="Extract structured customer requirements from call transcript or text.",
            )
        )
    except Exception:
        pass

    try:
        from backend.services.property_service import search_properties

        def _search_wrapper(**kwargs: Any) -> Dict[str, Any]:
            return {"properties": search_properties(**kwargs)}

        tool_registry.register(
            ToolContract(
                name="search_properties",
                handler=_search_wrapper,
                input_model=SearchPropertiesInput,
                output_model=SearchPropertiesOutput,
                read_only=True,
                description="Search properties matching filters.",
            )
        )
    except Exception:
        pass

    try:
        from backend.services.property_service import calculate_installments

        tool_registry.register(
            ToolContract(
                name="calculate_installments",
                handler=calculate_installments,
                input_model=CalculateInstallmentsInput,
                read_only=True,
                description="Calculate down payment and monthly installment schedule.",
            )
        )
    except Exception:
        pass

    try:
        from backend.schema.plan import load_plan
        from backend.services.plan_to_glb import export_glb

        def _export_glb_wrapper(plan_path: str, out_glb: str) -> Dict[str, Any]:
            p = Path(plan_path)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"Plan file not found: {plan_path}")
            plan = load_plan(p)
            saved = export_glb(plan, out_glb)
            return {"glb_path": str(saved)}

        tool_registry.register(
            ToolContract(
                name="export_glb",
                handler=_export_glb_wrapper,
                input_model=ExportGlbInput,
                output_model=ExportGlbOutput,
                read_only=False,
                description="Deterministically export plan.json to a 3D GLB model.",
            )
        )
    except Exception:
        pass

    try:
        from backend.schema.design import DesignPreferences
        from backend.schema.plan import load_plan
        from backend.schema.state import CustomPiece
        from backend.services.furniture_placer import stage_plan

        def _stage_plan_wrapper(
            plan_path: str,
            style: Optional[str] = None,
            preferences: Optional[Dict[str, Any]] = None,
            planner: str = "rules",
            custom_pieces: Optional[List[Dict[str, Any]]] = None,
            seed: int = 42,
        ) -> Dict[str, Any]:
            p = Path(plan_path)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"Plan file not found: {plan_path}")
            plan = load_plan(p)
            prefs = DesignPreferences.from_loose(preferences or {})
            pieces = [CustomPiece.model_validate(item) for item in (custom_pieces or [])]
            staging = stage_plan(
                plan,
                style=style,
                preferences=prefs,
                planner=planner,
                custom_pieces=pieces,
                seed=seed,
            )
            return staging.model_dump()

        tool_registry.register(
            ToolContract(
                name="stage_plan",
                handler=_stage_plan_wrapper,
                input_model=StagePlanInput,
                read_only=False,
                description="Stage furniture inside a validated floor plan.",
            )
        )
    except Exception:
        pass

    try:
        from backend.services.walkthrough import build_walkthrough

        def _build_walkthrough_wrapper(**kwargs: Any) -> Dict[str, Any]:
            out = build_walkthrough(**kwargs)
            return {"walkthrough_path": str(out)}

        tool_registry.register(
            ToolContract(
                name="build_walkthrough",
                handler=_build_walkthrough_wrapper,
                input_model=BuildWalkthroughInput,
                output_model=BuildWalkthroughOutput,
                read_only=False,
                description="Render self-contained walkthrough HTML for a plan.",
            )
        )
    except Exception:
        pass

    try:
        from backend.services.vision_service import analyze_photo

        def _analyze_photo_wrapper(image_path: str) -> Dict[str, Any]:
            p = Path(image_path)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            return analyze_photo(p).model_dump()

        tool_registry.register(
            ToolContract(
                name="analyze_photo",
                handler=_analyze_photo_wrapper,
                input_model=AnalyzePhotoInput,
                read_only=True,
                description="Inspect a furniture photo with vision model.",
            )
        )
    except Exception:
        pass

    try:
        from backend.services.telegram_service import send_property_report

        tool_registry.register(
            ToolContract(
                name="send_property_report",
                handler=send_property_report,
                input_model=SendTelegramReportInput,
                output_model=SendTelegramReportOutput,
                read_only=False,
                description="Send formatted property report to Telegram chat.",
            )
        )
    except Exception:
        pass


register_default_tools()


# ---------- Node Contracts with Least-Privilege Tool Allowlists ----------
INPUT_GUARD_CONTRACT = NodeContract(
    node_name="input_guard",
    reads={"session_id", "user_query", "user_req_text", "guard_prechecked"},
    writes={"guard_blocked", "guard_category", "agent_response", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

INPUT_NODE_CONTRACT = NodeContract(
    node_name="input_extraction",
    reads={"micro_intent", "user_query", "user_req_text", "user_req_audio_path", "user_input_type", "customer_reqs",
           "asr_confidence"},
    writes={"user_req_text", "user_query", "customer_reqs", "top_properties", "selected_property_id", "selected_property", "error_message"},
    allowed_tools={"extract_requirements"},
    max_repair_rounds=3,
)

SUPERVISOR_ROUTER_CONTRACT = NodeContract(
    node_name="supervisor_router",
    reads={"user_query", "current_stage", "macro_intent", "uploaded_sketch_path"},
    writes={"macro_intent", "micro_intent", "agent_response", "quick_actions", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

DETECT_INTENT_CONTRACT = NodeContract(
    node_name="detect_micro_intent",
    reads={"micro_intent", "user_query"},
    writes={"micro_intent", "intent_confidence", "intent_reason", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

MATCH_PROPERTIES_CONTRACT = NodeContract(
    node_name="match_properties",
    reads={"customer_reqs", "macro_intent", "micro_intent"},
    writes={
        "top_properties",
        "total_found",
        "used_fallback",
        "available_deal_types",
        "current_stage",
        "error_message",
    },
    allowed_tools={"search_properties", "calculate_installments"},
    max_repair_rounds=3,
)

SELECT_PROPERTY_CONTRACT = NodeContract(
    node_name="select_property",
    reads={"selected_property_id", "top_properties"},
    writes={"selected_property_id", "selected_property", "current_stage", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

ROUTING_NODE_CONTRACT = NodeContract(
    node_name="routing",
    reads={"model_state"},
    writes={"next_step", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

SKETCH_TO_SVG_CONTRACT = NodeContract(
    node_name="sketch_to_svg",
    reads={"uploaded_sketch_path"},
    writes={"svg_data", "error_message"},
    allowed_tools=set(),
    max_repair_rounds=3,
)

STAGING_3D_CONTRACT = NodeContract(
    node_name="staging_3d",
    reads={"selected_property"},
    writes={"model_state", "error_message"},
    allowed_tools={"export_glb", "build_walkthrough"},
    max_repair_rounds=3,
)

FURNITURE_CONTRACT = NodeContract(
    node_name="furniture",
    reads={"selected_property", "model_state", "furniture_state"},
    writes={"furniture_state", "next_step", "error_message"},
    allowed_tools={"analyze_photo", "stage_plan", "build_walkthrough"},
    max_repair_rounds=3,
)

TELEGRAM_REPORT_CONTRACT = NodeContract(
    node_name="telegram_report",
    reads={"session_id", "telegram_chat_id", "selected_property", "booking_data"},
    writes={"telegram_report_sent", "agent_response", "error_message"},
    allowed_tools={"send_property_report"},
    max_repair_rounds=3,
)

guarded_input_guard = apply_node_contract(INPUT_GUARD_CONTRACT)(input_guard_node)
guarded_input_node = apply_node_contract(INPUT_NODE_CONTRACT)(input_node)
guarded_supervisor_router = apply_node_contract(SUPERVISOR_ROUTER_CONTRACT)(supervisor_router_node)
guarded_detect_intent = apply_node_contract(DETECT_INTENT_CONTRACT)(detect_intent_node)
guarded_match_properties = apply_node_contract(MATCH_PROPERTIES_CONTRACT)(match_properties_node)
guarded_select_property = apply_node_contract(SELECT_PROPERTY_CONTRACT)(select_property_node)
guarded_routing_node = apply_node_contract(ROUTING_NODE_CONTRACT)(routing_node)
guarded_telegram_report = apply_node_contract(TELEGRAM_REPORT_CONTRACT)(telegram_report_node)
guarded_sketch_to_svg = apply_node_contract(SKETCH_TO_SVG_CONTRACT)(sketch_to_svg_node)
guarded_staging_3d = apply_node_contract(STAGING_3D_CONTRACT)(staging_3d_node)
guarded_furniture = apply_node_contract(FURNITURE_CONTRACT)(furniture_node)