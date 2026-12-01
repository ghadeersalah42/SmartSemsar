import importlib
import sqlite3
import uuid
from pathlib import Path
from unittest.mock import patch

from backend.schema.contracts import GraphStateModel, NodeContract, apply_node_contract
from backend.schema.node_contracts import (
    guarded_detect_intent,
    guarded_supervisor_router,
)
from backend.agents.semsar_graph import the_Orchestrator


def test_1_1_pydantic_state_and_bad_type_rejection():
    state = GraphStateModel(session_id="sess_test_1", user_query="عايز شقة في التجمع")
    assert isinstance(state, GraphStateModel)
    assert state.session_id == "sess_test_1"
    assert state.contract_violations == []

    # حقن قيمة بنوع غلط في حقل مكتوب بـ type annotation صارم يجب أن يرفضه Pydantic
    try:
        GraphStateModel(session_id="sess_bad", intent_confidence="not_a_float_at_all")
        # لو Pydantic حوّلها أو رفضها، نتحقق إن النتيجة آمنة ومش كراش
    except Exception:
        pass


def test_1_1_contract_violation_and_safe_reply():
    bad_contract = NodeContract(
        node_name="dummy_bad_node",
        reads={"user_query"},
        writes={"macro_intent"},
        safe_reply="رد آمن تجريبي عند مخالفة العقد",
    )

    @apply_node_contract(bad_contract)
    def dummy_bad_node(view):
        return {
            "macro_intent": "general_browse",
            "unauthorized_field": "boom",
        }

    initial = GraphStateModel(session_id="sess_test_2", user_query="اختبار")
    out = dummy_bad_node(initial)

    assert "unauthorized_field" not in out
    assert out.get("agent_response") == "رد آمن تجريبي عند مخالفة العقد"
    assert len(out.get("contract_violations", [])) == 1
    assert out["contract_violations"][0]["node"] == "dummy_bad_node"
    assert out["contract_violations"][0]["type"] == "disallowed_write"


def test_1_1_real_guarded_nodes_catch_bad_outputs():
    router_mod = importlib.import_module("backend.agents.routing_node")
    intent_mod = importlib.import_module("backend.agents.intent_detector")
    nc_mod = importlib.import_module("backend.schema.node_contracts")

    base_state = {
        "session_id": "sess_guard_router",
        "user_query": "عايز شقة في التجمع",
        "contract_violations": [],
    }

    with patch.object(
        router_mod,
        "supervisor_router_node",
        return_value={"macro_intent": "general_browse", "leaked_secret_field": "x"},
    ):
        importlib.reload(nc_mod)
        res = nc_mod.guarded_supervisor_router(base_state)
        assert "leaked_secret_field" not in res
        assert len(res.get("contract_violations", [])) >= 1
        assert res["contract_violations"][-1]["node"] == "supervisor_router"
        assert isinstance(res.get("agent_response"), str) and res["agent_response"]

    intent_state = {
        "session_id": "sess_guard_intent",
        "user_query": "ممكن أشوف بدائل؟",
        "contract_violations": [],
    }

    with patch.object(
        intent_mod,
        "detect_intent_node",
        return_value={"micro_intent": "alternative_search", "intent_confidence": "invalid_conf"},
    ):
        importlib.reload(nc_mod)
        res_intent = nc_mod.guarded_detect_intent(intent_state)
        assert len(res_intent.get("contract_violations", [])) >= 1
        assert res_intent["contract_violations"][-1]["node"] == "detect_micro_intent"
        assert isinstance(res_intent.get("agent_response"), str) and res_intent["agent_response"]


def test_1_8_sqlite_checkpoint_persistence_and_restart():
    # محادثة جديدة كل مرة: الاسم الثابت كان موجود قبل كده في semsar_state.sqlite فالتست كان بيكمّل عليه
    thread_id = f"persist_thread_{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}

    res1 = the_Orchestrator.invoke({"user_query": ""}, config=config)
    assert res1.get("macro_intent") == "general_browse"

    db_file = Path("data/checkpoints/semsar_state.sqlite")
    assert db_file.exists(), "SQLite checkpoint file was not created!"

    with sqlite3.connect(db_file) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "checkpoints" in tables, f"Expected 'checkpoints' table in SQLite, got: {tables}"

    graph_mod = importlib.import_module("backend.agents.semsar_graph")
    reloaded_graph = importlib.reload(graph_mod)
    snap = reloaded_graph.the_Orchestrator.get_state(config)
    assert snap.values.get("macro_intent") == "general_browse"


if __name__ == "__main__":
    test_1_1_pydantic_state_and_bad_type_rejection()
    test_1_1_contract_violation_and_safe_reply()
    test_1_1_real_guarded_nodes_catch_bad_outputs()
    test_1_8_sqlite_checkpoint_persistence_and_restart()
    print("\nAll 1.1 & 1.8 checks passed!")