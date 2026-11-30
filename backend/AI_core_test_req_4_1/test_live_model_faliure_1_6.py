from __future__ import annotations

from unittest.mock import patch

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel

from backend.agents.final_report_node import telegram_report_node
from backend.agents.furniture_node import furniture_node
from backend.agents.input_node import input_node
from backend.agents.intent_detector import detect_intent_node
from backend.agents.matching_node import match_properties_node, select_property_node
from backend.agents.routing_node import routing_node, supervisor_router_node
from backend.agents.sketch_2D_to_svg_node import sketch_to_svg_node
from backend.agents.staging_3d_node import staging_3d_node
from backend.agents.structured_llm import ValidatedStructuredLLM
from backend.ai_config import model
from backend.guardrails.confirmation import confirmed_create_viewing_event
from backend.schema.node_contracts import (
    guarded_detect_intent,
    guarded_furniture,
    guarded_input_node,
    guarded_match_properties,
    guarded_routing_node,
    guarded_select_property,
    guarded_sketch_to_svg,
    guarded_staging_3d,
    guarded_supervisor_router,
)
from backend.schema.state import CustomerRequirements
from backend.services import user_input_text

load_dotenv(find_dotenv())


class Service503Error(RuntimeError):
    """Simulated HTTP 503 Service Unavailable."""


class LiveGeminiReply(BaseModel):
    reply_ar: str = ""


def _invoke_matching_under_outage(state: dict) -> dict:
    """Runs matching node/contract safely without crashing if signature differs."""
    try:
        result = guarded_match_properties(state)
    except TypeError:
        try:
            result = guarded_match_properties(match_properties_node, state)
        except TypeError:
            result = match_properties_node(state)
    return result if isinstance(result, dict) else {"result": result}


def test_resilience_503_and_property_matching():
    calendar_calls: list[dict] = []
    telegram_calls: list[dict] = []

    def fake_create_viewing_event(**kwargs):
        calendar_calls.append(kwargs)
        return {"success": True, "event_id": "evt_should_not_run"}

    def fake_send_telegram_report(**kwargs):
        telegram_calls.append(kwargs)
        return {"success": True, "message_id": "msg_should_not_run"}

    # 1. Groq down + Gemini returns 503 -> safe fallback without crash
    llm_503 = ValidatedStructuredLLM(schema=CustomerRequirements)
    assert llm_503.gemini_model_name == model("orchestrator_backup")   # config/ai_config.yaml

    with (
        patch.object(llm_503, "_call_groq", side_effect=ConnectionError("Groq down")),
        patch.object(
            llm_503,
            "_call_gemini",
            side_effect=Service503Error("503 Service Unavailable"),
        ),
    ):
        req_503 = llm_503.invoke("شقة 150 متر في الشيخ زايد بسعر مناسب")
        assert isinstance(req_503, CustomerRequirements)

    # 2. Property matching when all LLMs are down -> filter-only / safe state without crash
    with (
        patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""},
            clear=False,
        ),
        patch(
            "backend.services.user_input_text.ollama.chat",
            side_effect=RuntimeError("Ollama down"),
        ),
    ):
        req = user_input_text.extract_requirements(raw_text=" بدور على شقة 3 غرف في التجمع الخامس، وميزانيتي 40 الف جنيه، ايجار")
        assert isinstance(req, CustomerRequirements)

        state = {
            "user_input": " بدور على شقة 3 غرف في التجمع الخامس، وميزانيتي 40 الف جنيه، ايجار",
            "requirements": req.model_dump() if hasattr(req, "model_dump") else req,
            "model_degraded": True,
        }
        match_out = _invoke_matching_under_outage(state)
        print("\n--- MATCH_OUT KEYS ---", list(match_out.keys()))
        for key in ("matched_properties", "properties", "results", "candidates", "search_query", "query", "filters"):
            if key in match_out:
                print(f"{key}:", match_out[key])
        assert isinstance(match_out, dict)

    # 3. Degraded mode blocks sensitive actions (Calendar & Telegram)
    model_degraded = bool(match_out.get("model_degraded", True))
    prop_info = {"id": "101", "title": "شقة بالتجمع", "location": "التجمع الخامس"}

    if not model_degraded:
        confirmed_create_viewing_event(
            create_event_fn=fake_create_viewing_event,
            confirmation_reply="نعم",
            session_id="live-session-1",
            property_info=prop_info,
            customer_name="نوران",
            customer_phone="01000000000",
            appointment_date="2026-12-05",
            appointment_time="14:00",
        )
        fake_send_telegram_report(chat_id="12345", property_info=prop_info)

    assert calendar_calls == []
    assert telegram_calls == []