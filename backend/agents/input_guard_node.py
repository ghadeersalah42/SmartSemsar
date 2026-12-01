"""input_guard_node.py: أول node في الجراف بيفحص رسالة العميل (Round 4, R4.2).

قبل كده الفحص كان في شاشة الشات بس، فأي حد بيكلم الجراف من غيرها (API، تست، قناة تانية) مكانش بيتفحص.
دلوقتي كل تشغيل جديد للجراف بيبدأ هنا:

    START -> input_guard -> (blocked) END
                         -> supervisor_router -> ...

شاشة الشات بتفحص الرسالة مع الرسايل اللي قبلها (check_conversation) قبل ما تبعتها، وبتبعت
guard_prechecked = نفس النص، فالـ node هنا مبيفحصش تاني (منغير ما ندفع تمن طلب Groq مرتين).
أي قناة تانية مبتبعتش الحقل ده، فالرسالة بتتفحص هنا بالقواعد والموديل.
الردود على أسئلة البوت (Command(resume=...)) مبتعديش على START، فدي الشاشة هي اللي بتفحصها.
"""
from __future__ import annotations

import os

from backend.guardrails.input_guard import check_input
from backend.guardrails.safety_gate import mark_checks


def _text(state) -> str:
    return str(state.get("user_query") or state.get("user_req_text") or "")


def input_guard_node(state) -> dict:
    text = _text(state)
    if text and state.get("guard_prechecked") == text:
        return {"guard_blocked": False, "guard_category": None}
    use_llm = os.getenv("SMARTSEMSAR_LLM_GUARD", "1") == "1"
    result = check_input(text, use_llm=use_llm)
    if not use_llm:
        mark_checks(state.get("session_id"), ok=False)
    elif result.llm_attempted:
        mark_checks(state.get("session_id"), ok=result.llm_checked)
    if result.blocked:
        return {"guard_blocked": True, "guard_category": result.category, "agent_response": result.reply}
    return {"guard_blocked": False, "guard_category": None}


def route_after_guard(state) -> str:
    blocked = state.get("guard_blocked") if isinstance(state, dict) else getattr(state, "guard_blocked", None)
    return "blocked" if blocked else "continue"
