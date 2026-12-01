"""final_report_node.py: يبعت تقرير الشقة على تليجرام.

الرسالة اللي بتطلع للعميل مبنية على نتيجة send_property_report بس: لو الإرسال فشل أو تليجرام
مش متربط، البوت مبيقولش "اتبعت" (قبل كده كانت بترجع "اتبعت على واتساب" من غير ما تبعت حاجة).
"""
from backend.guardrails.confirmation import (confirm_sensitive_action,record_action_execution)
from backend.schema.state import AgentState
from backend.guardrails.actions import action_reply


def _send_property_report(**kwargs) -> dict:
    """تليجرام موجود في smart_semsar_ui/services (بيستورد نفسه كـ services.xxx)"""
    import os
    import sys
    ui_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "smart_semsar_ui"))
    if ui_dir not in sys.path:
        sys.path.append(ui_dir)
    from services.telegram_service import send_property_report
    return send_property_report(**kwargs)


def telegram_report_node(state: AgentState) -> dict:
    print("\n📱 [Node] Sending property report on Telegram...")
    session_id = str(state.get("session_id") or "default")
    chat_id = state.get("telegram_chat_id")
    prop = state.get("selected_property")

    if not chat_id:
        result = {"success": False, "error": "اربط حسابك على تليجرام الأول عشان التقرير يتبعتلك."}
        return {
            "telegram_report_sent": False,
            "agent_response": action_reply("telegram_report", result),
        }

    if prop is None:
        result = {"success": False, "error": "مفيش شقة متختارة لسه."}
        return {
            "telegram_report_sent": False,
            "agent_response": action_reply("telegram_report", result),
        }

    # R4.2.3: فحوصات الأمان واقعة -> مفيش إرسال (ولا حتى سؤال تأكيد)
    from backend.guardrails.safety_gate import blocked_action
    refusal = blocked_action("send_property_report", session_id)
    if refusal:
        return {"telegram_report_sent": False, "agent_response": refusal["error"]}

    info = prop.model_dump() if hasattr(prop, "model_dump") else dict(prop)
    info.setdefault("id", info.get("property_id"))

    confirmed_map = dict(state.get("confirmed_actions") or {})
    is_confirmed = confirm_sensitive_action(
        action_name="send_property_report",
        session_id=session_id,
        prompt_message=(
            f"هل تؤكد إرسال تقرير العقار ({info.get('title', 'المحدد')}) "
            f"على تليجرام؟ اكتب «نعم» أو «yes» للتأكيد."
        ),
        preview={
            "chat_id": chat_id,
            "property_id": info.get("id"),
            "has_booking": bool(state.get("booking_data")),
        },
        already_confirmed=bool(confirmed_map.get("send_property_report")),
    )

    if not is_confirmed:
        record_action_execution(
            action_name="send_property_report",
            session_id=session_id,
            executed=False,
            metadata={"reason": "not_confirmed_by_client", "property_id": info.get("id")},
        )
        return {
            "telegram_report_sent": False,
            "agent_response": "تم إلغاء إرسال التقرير لأنك لم تؤكد العملية بـ «نعم».",
        }

    try:
        result = _send_property_report(
            chat_id=chat_id,
            property_info=info,
            booking_data=state.get("booking_data"),
        )
    except Exception as e:
        from backend.guardrails.output_guard import client_error
        result = {"success": False, "error": client_error("telegram report", e)}   # R4.2.5: مش str(e)

    sent = result.get("success") is True
    record_action_execution(
        action_name="send_property_report",
        session_id=session_id,
        executed=sent,
        metadata={"property_id": info.get("id"), "chat_id": chat_id},
    )

    updated_confirmed = {**confirmed_map, "send_property_report": False}
    return {
        "telegram_report_sent": sent,
        "confirmed_actions": updated_confirmed,
        "agent_response": action_reply("telegram_report", result),
    }