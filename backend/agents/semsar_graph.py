import sqlite3
from collections import defaultdict
from pathlib import Path

from langgraph.graph import StateGraph, START, END

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    _HAS_SQLITE_SAVER = True
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver
    _HAS_SQLITE_SAVER = False

from backend.guardrails.pii import install_langsmith_masking
install_langsmith_masking()      # أرقام التليفونات والأسامي بتتخفي قبل ما أي trace يتبعت لـ LangSmith

from backend.schema.contracts import DEFAULT_RECURSION_LIMIT, GraphStateModel
from backend.agents.input_guard_node import route_after_guard
from backend.schema.node_contracts import (
    guarded_input_guard,
    guarded_supervisor_router,
    guarded_detect_intent,
    guarded_input_node,
    guarded_match_properties,
    guarded_select_property,
    guarded_sketch_to_svg,
    guarded_staging_3d,
    guarded_routing_node,
    guarded_furniture,
)

MAX_STAGING_RETRIES = 2
_staging_retry_counts: dict[str, int] = defaultdict(int)


def _get_field(state, key: str, default=None):
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def build_graph_config(thread_id: str, recursion_limit: int = DEFAULT_RECURSION_LIMIT) -> dict:
    """Build LangGraph runtime config with an explicit bounded recursion_limit."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": max(1, int(recursion_limit)),
    }

def _route_after_staging(state: GraphStateModel) -> str:
    step = _get_field(state, "next_step")
    if step == "retry":
        sid = str(_get_field(state, "session_id") or "default_session")
        _staging_retry_counts[sid] += 1
        if _staging_retry_counts[sid] > MAX_STAGING_RETRIES:
            return "error"
        return "retry"
    return step or "error"


builder = StateGraph(GraphStateModel)

builder.add_node("input_guard", guarded_input_guard)            # R4.2: كل رسالة جديدة بتتفحص هنا الأول
builder.add_node("supervisor_router", guarded_supervisor_router)
builder.add_node("detect_micro_intent", guarded_detect_intent)
builder.add_node("input_extraction", guarded_input_node)
builder.add_node("match_properties", guarded_match_properties)
builder.add_node("select_property", guarded_select_property)
builder.add_node("sketch_to_svg", guarded_sketch_to_svg)
builder.add_node("staging_3d", guarded_staging_3d)
builder.add_node("routing", guarded_routing_node)
builder.add_node("furniture", guarded_furniture)
builder.add_edge(START, "input_guard")
builder.add_conditional_edges("input_guard", route_after_guard,
                              {"blocked": END, "continue": "supervisor_router"})


def route_macro_intent(state: GraphStateModel) -> str:
    intent = _get_field(state, "macro_intent")

    if intent == "search_by_reqs":
        return "user_enter_reqs_in_intent_detector"  # intent detector + micro intent= new search

    elif intent == "general_browse":
        return "Match_all_properties"

    elif intent == "sketch_based_search":
        return "sketch_to_svg"

    elif intent == "direct_sketch_staging":
        return "3D design stage"

    elif intent in ["request_sketch_upload"]:  # route to S2 or S4
        # يتوقف الجراف وينتظر رفع الصورة من العميل في الـ UI
        return END

    return END


builder.add_conditional_edges(
    "supervisor_router",
    route_macro_intent,
    {
        "user_enter_reqs_in_intent_detector": "detect_micro_intent",
        "sketch_to_svg": "sketch_to_svg",
        "Match_all_properties": "match_properties",
        "3D design stage": "staging_3d",
        END: END,
    },
)


def route_micro_intent(state: GraphStateModel) -> str:
    micro_intent = _get_field(state, "micro_intent")

    if micro_intent in ["new_search", "modify_search"]:
        print("new search / modify search here")
        return "input_reqs"

    elif micro_intent == "alternative_search":
        return "Alternate_match"

    elif micro_intent in ["property_inquiry", "booking_request", "positive_feedback", "negative_feedback"]:
        print("go to select property node")
        return "select_property"

    else:
        return "Match_all_properties"


builder.add_conditional_edges(
    "detect_micro_intent",
    route_micro_intent,
    {
        "input_reqs": "input_extraction",
        "Alternate_match": "match_properties",
        "Match_all_properties": "match_properties",
        "select_property": "select_property",
    },
)

builder.add_edge("input_extraction", "match_properties")
builder.add_edge("match_properties", END)

builder.add_edge("select_property", "staging_3d")
builder.add_edge("staging_3d", "routing")

builder.add_conditional_edges(
    "routing",
    _route_after_staging,
    {
        "furniture": "furniture",
        "retry": "staging_3d",
        "error": END,
    },
)
builder.add_edge("furniture", END)


if _HAS_SQLITE_SAVER:
    db_path = Path("data/checkpoints")
    db_path.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path / "semsar_state.sqlite"), check_same_thread=False)
    memory = SqliteSaver(conn)
else:
    memory = MemorySaver()

the_Orchestrator = builder.compile(checkpointer=memory)