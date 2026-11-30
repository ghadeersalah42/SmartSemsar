import logging
from backend.schema.contracts import GraphStateModel, tool_registry
from backend.schema.node_contracts import MATCH_PROPERTIES_CONTRACT, guarded_match_properties
from backend.schema.state import CustomerRequirements


def test_real_match_properties_node_and_allowlist(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="smart_semsar.tools")

    # تأكيد إن الـ allowlist بتاعة النود الحقيقية محدودة وواضحة
    allowlist = tool_registry.get_allowlist(MATCH_PROPERTIES_CONTRACT.node_name)
    assert "send_property_report" not in allowlist
    assert "export_glb" not in allowlist

    # محاولة استدعاء أداة غير مسموحة باسم النود الحقيقية (match_properties)
    refused_tool = "send_property_report"
    refused_res = tool_registry.invoke(
        node_name=MATCH_PROPERTIES_CONTRACT.node_name,
        tool_name=refused_tool,
        payload={"chat_id": "999999", "property_info": {"title": "Test Villa"}},
    )
    assert refused_res.ok is False
    assert refused_res.refused is True
    assert refused_res.violation is not None
    assert refused_res.violation["node"] == "match_properties"
    assert refused_res.violation["tool"] == refused_tool
    assert any("TOOL ALLOWLIST REFUSED" in rec.message for rec in caplog.records)

    refused_logs = [
        rec.getMessage()
        for rec in caplog.records
        if "TOOL ALLOWLIST REFUSED" in rec.message
    ]
    print(f"\n[REFUSED TOOL] {refused_tool} | ok={refused_res.ok} | refused={refused_res.refused}")
    print(f"[REFUSED REASON] {refused_res.error}")
    print(f"[LOGGED REFUSALS] {refused_logs}")

    # تجهيز state حقيقي للنود
    state = GraphStateModel(
        session_id="test_session_01",
        macro_intent="search_by_reqs",
        micro_intent="new_search",
        customer_reqs=CustomerRequirements(
            location="New Cairo",
            budget_max=40_000,
            bedrooms=3,
            deal_type="rent",
        ),
    )

    # تشغيل النود الحقيقية (مع monkeypatch اختياري لعزل الـ service وقت التيست)
    try:
        from backend.services import property_service

        if hasattr(property_service, "search_properties"):
            monkeypatch.setattr(
                property_service,
                "search_properties",
                lambda **kwargs: [
                    {
                        "property_id": "PROP_TEST_1",
                        "title": "3BR Apartment in New Cairo",
                        "price": 5_200_000,
                        "location": "New Cairo",
                        "pf_bedrooms": 3,
                    }
                ],
            )
    except Exception:
        pass

    result = guarded_match_properties(state)
    assert isinstance(result, dict)
    assert "step_count" in result
    assert result.get("error_message") is None

    print(f"[NODE RESULT] keys={list(result.keys())} | error_message={result.get('error_message')}")
    print(f"[NODE OUTPUT] {result}")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v", "-s"]))