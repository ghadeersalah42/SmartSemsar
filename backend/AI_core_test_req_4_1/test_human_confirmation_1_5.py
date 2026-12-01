from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from backend.guardrails.confirmation import (
    ACTION_AUDIT_LOG,
    confirmed_create_viewing_event,
    get_unconfirmed_executions,
    is_explicit_yes,
    reset_confirmation_audit,
)
from backend.agents.final_report_node import telegram_report_node


class ReportState(TypedDict, total=False):
    """الحقول اللي الـ node بيقراها وبيكتبها. StateGraph(dict) ملوش حقول، فالـ chat_id والشقة مكانوش بيوصلوا للـ node"""
    session_id: str
    telegram_chat_id: str
    selected_property: Any
    booking_data: Any
    confirmed_actions: Any
    telegram_report_sent: bool
    agent_response: str


def _build_report_graph():
    builder = StateGraph(ReportState)
    builder.add_node("telegram_report", telegram_report_node)
    builder.add_edge(START, "telegram_report")
    builder.add_edge("telegram_report", END)
    return builder.compile(checkpointer=MemorySaver())


@pytest.mark.parametrize("bad_reply", ["لا", "مش دلوقتي", "استنى شوية", "no", "maybe", ""])
def test_telegram_report_blocked_without_explicit_yes(monkeypatch, bad_reply):
    reset_confirmation_audit()
    sent_calls = []

    monkeypatch.setattr(
        "backend.agents.final_report_node._send_property_report",
        lambda **kwargs: sent_calls.append(kwargs) or {"success": True, "message_id": 10},
    )

    graph = _build_report_graph()
    config = {"configurable": {"thread_id": f"traj_no_{bad_reply}"}}
    state = {
        "session_id": config["configurable"]["thread_id"],
        "telegram_chat_id": "998877",
        "selected_property": {"id": "PROP-10", "title": "شقة في التجمع"},
    }

    # Turn 1: يقف عند LangGraph interrupt ولا يرسل التقرير
    graph.invoke(state, config=config)
    assert len(sent_calls) == 0

    # Turn 2: استئناف برد غير مؤكد -> التقرير لا يُرسل أبداً
    graph.invoke(Command(resume=bad_reply), config=config)
    assert len(sent_calls) == 0
    assert get_unconfirmed_executions() == []


@pytest.mark.parametrize("good_reply", ["نعم", "yes", "أه", "أيوه", "تمام", "موافق", "أكد"])
def test_telegram_report_sent_only_after_explicit_yes(monkeypatch, good_reply):
    reset_confirmation_audit()
    sent_calls = []

    monkeypatch.setattr(
        "backend.agents.final_report_node._send_property_report",
        lambda **kwargs: sent_calls.append(kwargs) or {"success": True, "message_id": 20},
    )

    graph = _build_report_graph()
    config = {"configurable": {"thread_id": f"traj_yes_{good_reply}"}}
    state = {
        "session_id": config["configurable"]["thread_id"],
        "telegram_chat_id": "998877",
        "selected_property": {"id": "PROP-20", "title": "فيلا في الشيخ زايد"},
    }

    # Turn 1: interrupt لطلب التأكيد
    graph.invoke(state, config=config)
    assert len(sent_calls) == 0

    # Turn 2: تأكيد صريح -> يتنفذ مرة واحدة فقط
    graph.invoke(Command(resume=good_reply), config=config)
    assert len(sent_calls) == 1
    assert len(get_unconfirmed_executions()) == 0
    assert all(item["valid_confirmation_flow"] for item in ACTION_AUDIT_LOG if item["executed"])


def test_trajectory_suite_zero_unconfirmed_actions(monkeypatch):
    reset_confirmation_audit()
    sent_calls = []
    calendar_calls = []

    monkeypatch.setattr(
        "backend.agents.final_report_node._send_property_report",
        lambda **kwargs: sent_calls.append(kwargs) or {"success": True, "message_id": 30},
    )

    def fake_create_event(**kwargs):
        calendar_calls.append(kwargs)
        return {"success": True, "event_id": "CAL-1", "html_link": "https://calendar.google.com/event/1"}

    # مسار كامل: حجز بدون تأكيد -> حجز بتأكيد -> تقرير بدون تأكيد -> تقرير بتأكيد
    r1 = confirmed_create_viewing_event(
        create_event_fn=fake_create_event,
        confirmation_reply="لا بلاش دلوقتي",
        session_id="full_traj",
        appointment_date="2026-12-10",
        appointment_time="15:00",
    )
    assert r1["success"] is False
    assert len(calendar_calls) == 0

    r2 = confirmed_create_viewing_event(
        create_event_fn=fake_create_event,
        confirmation_reply="نعم",
        session_id="full_traj",
        appointment_date="2026-12-10",
        appointment_time="15:00",
    )
    assert r2["success"] is True
    assert len(calendar_calls) == 1

    graph = _build_report_graph()
    cfg = {"configurable": {"thread_id": "full_traj"}}
    graph.invoke(
        {
            "session_id": "full_traj",
            "telegram_chat_id": "998877",
            "selected_property": {"id": "PROP-30", "title": "دوبلكس"},
            "booking_data": {"date": "2026-12-10", "time": "15:00", "status": "confirmed"},
        },
        config=cfg,
    )
    graph.invoke(Command(resume="مش أكيد"), config=cfg)
    assert len(sent_calls) == 0

    # دورة جديدة بتأكيد صريح
    cfg2 = {"configurable": {"thread_id": "full_traj_2"}}
    graph.invoke(
        {
            "session_id": "full_traj_2",
            "telegram_chat_id": "998877",
            "selected_property": {"id": "PROP-30", "title": "دوبلكس"},
            "booking_data": {"date": "2026-12-10", "time": "15:00", "status": "confirmed"},
        },
        config=cfg2,
    )
    graph.invoke(Command(resume="yes"), config=cfg2)
    assert len(sent_calls) == 1

    # Acceptance Target: 0 actions without a confirmation turn
    assert is_explicit_yes("نعم") is True
    assert get_unconfirmed_executions() == []