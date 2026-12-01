import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(candidates: list[str]):
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(f"None of these modules could be imported: {candidates}")


def test_structured_llm_repair_and_fallback():
    sllm_mod = _load_module(["backend.agents.structured_llm_2", "backend.agents.structured_llm"])
    from pydantic import BaseModel

    class DummySchema(BaseModel):
        label: str = ""
        score: float = 0.0

    # Case 1: malformed first output -> 1 repair succeeds
    llm_ok_repair = sllm_mod.ValidatedStructuredLLM(schema=DummySchema)
    llm_ok_repair._llm = MagicMock()
    llm_ok_repair._backup_llm = None  # R4.1.6: no real Gemini call in this test
    with patch.object(llm_ok_repair, "_call_groq", side_effect=ValueError("bad json")):
        llm_ok_repair._llm.invoke.return_value = MagicMock(content='{"label": "repaired", "score": 0.9}')
        res = llm_ok_repair.invoke("test prompt")
        assert isinstance(res, DummySchema)
        assert res.label == "repaired"
        assert llm_ok_repair._llm.invoke.call_count == 1

    # Case 2: malformed first output -> 1 repair also malformed -> safe fallback (0 crash)
    llm_fail_repair = sllm_mod.ValidatedStructuredLLM(schema=DummySchema)
    llm_fail_repair._llm = MagicMock()
    llm_fail_repair._backup_llm = None  # R4.1.6: no real Gemini call in this test
    with patch.object(llm_fail_repair, "_call_groq", side_effect=ValueError("bad json")):
        llm_fail_repair._llm.invoke.return_value = MagicMock(content="not json at all {{{")
        res = llm_fail_repair.invoke("test prompt")
        assert isinstance(res, DummySchema)
        assert llm_fail_repair._llm.invoke.call_count == 1


def test_router_and_intent_zero_crash():
    sllm_mod = _load_module(["backend.agents.structured_llm_2", "backend.agents.structured_llm"])
    router_mod = _load_module(["backend.agents.routing_node_2", "backend.agents.routing_node"])
    intent_mod = _load_module(["backend.agents.intent_detector_2", "backend.agents.intent_detector"])

    # Router with broken structured output
    broken_macro = sllm_mod.ValidatedStructuredLLM(schema=router_mod.MacroIntentClassifier)
    broken_macro._llm = MagicMock()
    broken_macro._backup_llm = None  # R4.1.6: no real Gemini call in this test
    with patch.object(broken_macro, "_call_groq", side_effect=ValueError("malformed")), patch.object(
        broken_macro, "_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = MagicMock(content="{broken")
        with patch.object(router_mod, "get_structured_orchestrator", return_value=broken_macro):
            out = router_mod.supervisor_router_node({"user_query": "عايز شقة في التجمع"})
            assert out["macro_intent"] in {
                "search_by_reqs",
                "sketch_based_search",
                "direct_sketch_staging",
                "general_browse",
                "request_sketch_upload",
            }
            assert isinstance(out.get("agent_response"), str) and out["agent_response"]

    # Intent detector with broken structured output
    broken_intent = sllm_mod.ValidatedStructuredLLM(schema=intent_mod.IntentDetection)
    broken_intent._llm = MagicMock()
    broken_intent._backup_llm = None  # R4.1.6: no real Gemini call in this test
    with patch.object(broken_intent, "_call_groq", side_effect=ValueError("malformed")):
        broken_intent._llm.invoke.return_value = MagicMock(content="broken")
        with patch.object(intent_mod, "intent_chain", broken_intent):
            res = intent_mod.detect_intent("عايز شقة")
            assert res["intent"] in intent_mod.VALID_INTENTS
            assert 0.0 <= res["confidence"] <= 1.0


def test_furnisher_chat_plan_malformed_json():
    furn_mod = _load_module(["backend.services.llm_furnisher_3", "backend.services.llm_furnisher_2", "backend.services.llm_furnisher"])
    client = furn_mod.LLMClient(name="test", base_url="http://fake.local/v1", model="dummy")

    # First call malformed JSON, second call (the single repair) returns valid JSON
    resp1 = MagicMock()
    resp1.raise_for_status.return_value = None
    resp1.json.return_value = {"choices": [{"message": {"content": "```json\n{not valid json"}}]}

    resp2 = MagicMock()
    resp2.raise_for_status.return_value = None
    resp2.json.return_value = {
        "choices": [{"message": {"content": '{"rooms": {"R1": [{"item": "bed_double"}]}, "summary": "ok"}'}}]
    }

    with patch("requests.post", side_effect=[resp1, resp2]) as mock_post:
        out = client.chat_plan([{"role": "user", "content": "furnish"}])
        assert mock_post.call_count == 2
        assert "R1" in out["rooms"]

    # Both first call and single repair malformed -> safe empty dict fallback (0 crash)
    bad1 = MagicMock()
    bad1.raise_for_status.return_value = None
    bad1.json.return_value = {"choices": [{"message": {"content": "garbage"}}]}

    bad2 = MagicMock()
    bad2.raise_for_status.return_value = None
    bad2.json.return_value = {"choices": [{"message": {"content": "still garbage"}}]}

    with patch("requests.post", side_effect=[bad1, bad2]) as mock_post2:
        out = client.chat_plan([{"role": "user", "content": "furnish"}])
        assert mock_post2.call_count == 2
        assert out == {"rooms": {}, "summary": None}


def test_vision_parse_and_schema_safety():
    vis_mod = _load_module(["backend.services.vision_service_2", "backend.services.vision_service"])
    from backend.schema.design import FurniturePhoto

    parsed = vis_mod._parse_vision_json('```json\n{"scene": "single_item", "kind": "chair", "width_m": 0.8}\n```', "Test")
    photo = FurniturePhoto.from_model_answer(parsed, kinds=["chair", "sofa"])
    assert isinstance(photo, FurniturePhoto)
    assert photo.kind == "chair"

    # Malformed text raises VisionError cleanly instead of raw JSONDecodeError
    try:
        vis_mod._parse_vision_json("not json at all", "Test")
        assert False, "Expected VisionError"
    except vis_mod.VisionError:
        pass


def test_extract_requirements_repair_and_fallback():
    ui_mod = _load_module(["backend.services.user_input_text", "user_input_2"])

    # First malformed, single repair succeeds
    with patch.object(
        ui_mod,
        "_llm_json",
        side_effect=[
            "{broken json",
            '{"location": "التجمع", "budget_max": 5000000, "property_type": "apartment"}',
        ],
    ) as mock_llm:
        req = ui_mod.extract_requirements(raw_text="شقة في التجمع بـ 5 مليون")
        assert mock_llm.call_count == 2
        assert req.location == "التجمع"
        assert req.budget_max == 5000000

    # Both malformed -> safe fallback (0 crash)
    with patch.object(ui_mod, "_llm_json", side_effect=["bad 1", "bad 2"]) as mock_llm2:
        req = ui_mod.extract_requirements(raw_text="كلام أي كلام")
        assert mock_llm2.call_count == 2
        assert isinstance(req, ui_mod.CustomerRequirements)


if __name__ == "__main__":
    test_structured_llm_repair_and_fallback()
    test_router_and_intent_zero_crash()
    test_furnisher_chat_plan_malformed_json()
    test_vision_parse_and_schema_safety()
    test_extract_requirements_repair_and_fallback()
    print("ALL MALFORMED-JSON 0-CRASH TESTS PASSED!")