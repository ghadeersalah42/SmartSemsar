from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from langgraph.types import interrupt

SENSITIVE_ACTIONS = ("book_viewing", "send_property_report")

_EXPLICIT_YES_RE = re.compile(
    r"^\s*(yes|y|yeah|yep|ok|okay|confirm|confirmed|sure|proceed|"
    r"اه|أه|آه|ايه|ايوه|أيوه|نعم|تمام|ماشي|موافق|موافقة|أكد|اكد|تأكيد|ابعت|ارسل|احجز)\s*[.!?؟!]*\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)

# سجل لمراجعة المسار (Trajectory Audit): يراقب كل تنفيذ لإجراء حساس
ACTION_AUDIT_LOG: List[Dict[str, Any]] = []
PENDING_CONFIRMATIONS: Dict[str, Dict[str, Any]] = {}


def reset_confirmation_audit() -> None:
    """تصفير سجل المراجعة بين اختبارات الـ trajectory."""
    ACTION_AUDIT_LOG.clear()
    PENDING_CONFIRMATIONS.clear()


def is_explicit_yes(reply: Any) -> bool:
    """يرجع True فقط لو العميل أدى موافقة صريحة."""
    if isinstance(reply, bool):
        return reply
    if isinstance(reply, dict):
        if "confirmed" in reply:
            return bool(reply["confirmed"])
        reply = reply.get("reply") or reply.get("text") or reply.get("user_reply")
    if not isinstance(reply, str):
        return False
    return bool(_EXPLICIT_YES_RE.match(reply.strip()))


def record_action_execution(
    *,
    action_name: str,
    session_id: str = "default",
    executed: bool,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """يسجّل حدوث الإجراء مع التحقق هل سبقه طلب تأكيد وموافقة صريحة أم لا."""
    key = f"{session_id}:{action_name}"
    pending = PENDING_CONFIRMATIONS.get(key, {})
    had_interrupt = bool(pending.get("interrupted"))
    had_confirmation_turn = bool(pending.get("confirmed_in_turn"))

    entry = {
        "action": action_name,
        "session_id": session_id,
        "executed": executed,
        "had_interrupt": had_interrupt,
        "had_confirmation_turn": had_confirmation_turn,
        "valid_confirmation_flow": (not executed) or (had_interrupt and had_confirmation_turn),
        "metadata": metadata or {},
    }
    ACTION_AUDIT_LOG.append(entry)

    # استهلاك التأكيد بعد التنفيذ حتى لا يُعاد استخدامه لإجراء جديد بدون تأكيد جديد
    if executed and key in PENDING_CONFIRMATIONS:
        PENDING_CONFIRMATIONS[key]["confirmed_in_turn"] = False
        PENDING_CONFIRMATIONS[key]["interrupted"] = False

    return entry


def get_unconfirmed_executions() -> List[Dict[str, Any]]:
    """يرجع أي إجراء تم تنفيذه بدون دور تأكيد سابق."""
    return [
        item for item in ACTION_AUDIT_LOG
        if item.get("executed") is True and not item.get("valid_confirmation_flow")
    ]


def confirm_sensitive_action(
    *,
    action_name: str,
    prompt_message: str,
    session_id: str = "default",
    preview: Optional[Dict[str, Any]] = None,
    already_confirmed: bool = False,
) -> bool:
    """
    يوقف الجراف عبر LangGraph interrupt() لطلب تأكيد صريح قبل تنفيذ الإجراء.
    يرجع True فقط عند وجود موافقة صريحة.
    """
    key = f"{session_id}:{action_name}"
    state_entry = PENDING_CONFIRMATIONS.setdefault(
        key,
        {"interrupted": False, "confirmed_in_turn": False, "last_reply": None},
    )

    if already_confirmed:
        state_entry["interrupted"] = True
        state_entry["confirmed_in_turn"] = True
        return True

    state_entry["interrupted"] = True
    state_entry["confirmed_in_turn"] = False

    user_decision = interrupt(
        {
            "type": "human_confirmation",
            "action": action_name,
            "message": prompt_message,
            "preview": preview or {},
        }
    )

    state_entry["last_reply"] = user_decision
    confirmed = is_explicit_yes(user_decision)
    state_entry["confirmed_in_turn"] = confirmed
    return confirmed


def confirmed_create_viewing_event(
    *,
    create_event_fn,
    confirmation_reply: str | None,
    session_id: str = "default",
    **event_kwargs,
) -> dict:
    """لا ينفذ create_viewing_event إلا بعد موافقة صريحة من العميل، ولو فحوصات الأمان شغالة (R4.2.3)."""
    from backend.guardrails.safety_gate import blocked_action
    refusal = blocked_action("book_viewing", session_id)
    if refusal:
        return refusal
    if not is_explicit_yes(confirmation_reply):
        record_action_execution(
            action_name="book_viewing",
            session_id=session_id,
            executed=False,
            metadata={"reason": "missing_explicit_yes"},
        )
        return {
            "success": False,
            "error": "يلزم تأكيد صريح (مثل «نعم» أو «yes») قبل حجز الموعد على Google Calendar.",
        }

    # العميل اتسأل ورد بموافقة صريحة: نسجلها علشان سجل المراجعة ميعدّش الحجز كأنه من غير تأكيد
    PENDING_CONFIRMATIONS[f"{session_id}:book_viewing"] = {
        "interrupted": True, "confirmed_in_turn": True, "last_reply": confirmation_reply,
    }
    res = create_event_fn(**event_kwargs)
    record_action_execution(
        action_name="book_viewing",
        session_id=session_id,
        executed=res.get("success") is True,
        metadata={
            "date": event_kwargs.get("appointment_date"),
            "time": event_kwargs.get("appointment_time"),
        },
    )
    return res