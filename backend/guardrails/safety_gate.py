"""safety_gate.py: fail closed for actions (Round 4, R4.2.3).

لو فحوصات الأمان كلها واقعة (Groq والموديل المحلي، أو الفحص بالموديل مقفول)، البوت يفضل يرد على أسئلة
البحث، بس ممنوع يحجز أو يبعت تقرير (فيه بيانات العميل والشقة) لحد ما فحص يرجع يشتغل.

    mark_checks(session_id, ok=False)      # الـ input guard: ولا موديل قدر يفحص الرسالة
    refusal = blocked_action("book_viewing", session_id)
    if refusal: return refusal             # {"success": False, "error": SAFETY_DOWN_REPLY}

الحالة لكل جلسة. أي رسالة جاية بتتفحص بالموديل تاني، ولو الفحص اشتغل الـ actions بترجع تتفتح.
الرد القصير على سؤال البوت ("نعم") مبيتفحصش بالموديل، فمبيغيّرش الحالة: "نعم" مش هتفتح حجز والفحص واقع.
"""
from __future__ import annotations

import os
import threading
from typing import Optional

SAFETY_DOWN_REPLY = ("معلش، فحص الأمان عندي واقف دلوقتي 🙏 فمش هقدر أحجز معاينة أو أبعت تقارير لحد ما يرجع. "
                     "تقدر تكمّل البحث عادي، وجرّب الحجز كمان شوية.")
FORCE_DOWN_ENV = "SMARTSEMSAR_SAFETY_CHECKS_DOWN"      # "1" = اختبار: كل الفحوصات واقعة

_down: set[str] = set()
_lock = threading.Lock()


def mark_checks(session_id: Optional[str], ok: bool) -> None:
    """نتيجة آخر فحص بالموديل للجلسة دي"""
    key = str(session_id or "default")
    with _lock:
        (_down.discard if ok else _down.add)(key)


def actions_allowed(session_id: Optional[str] = None) -> bool:
    if os.getenv(FORCE_DOWN_ENV, "0") == "1":
        return False
    with _lock:
        return str(session_id or "default") not in _down


def blocked_action(action_name: str, session_id: Optional[str] = None) -> Optional[dict]:
    """None لو الـ action مسموح؛ غير كده نتيجة رفض جاهزة (ومتسجلة في الـ audit بتاع R4.1.5)"""
    if actions_allowed(session_id):
        return None
    from backend.guardrails.confirmation import record_action_execution
    from backend.guardrails.pii import get_logger
    get_logger("smartsemsar.safety_gate").warning("action %s refused: safety checks down", action_name)
    record_action_execution(action_name=action_name, session_id=str(session_id or "default"), executed=False,
                            metadata={"reason": "safety_checks_down"})
    return {"success": False, "error": SAFETY_DOWN_REPLY, "refused": "safety_checks_down"}


def reset() -> None:
    with _lock:
        _down.clear()
