import streamlit as st
from langgraph.types import Command
import os
from dotenv import load_dotenv, find_dotenv

import sys
import uuid
import time

LOADED_AT = time.time()     # app.py بيقارنه بتاريخ الملف عشان يعيد تحميله لو اتعدل

# استيراد خدمات تليجرام والتقسيط والتقويم: موجودة في smart_semsar_ui/services
# (بتستورد بعضها كـ services.xxx، فلازم فولدر smart_semsar_ui يبقى في الـ sys.path)
_UI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "smart_semsar_ui"))
if _UI_DIR not in sys.path:
    sys.path.append(_UI_DIR)
from services.telegram_service import (send_property_report, send_telegram_message,
                                       find_chat_by_username, is_telegram_configured)
from services.property_service import calculate_installments
from services.google_calendar_service import (
    create_viewing_event,
    is_google_calendar_configured,
    is_google_calendar_authenticated,
    authorize_google_calendar,
)

import datetime
from backend.agents.semsar_graph import build_graph_config
from backend.guardrails.input_guard import check_conversation, warm_up_local_guard
from backend.guardrails.output_guard import client_error, safe_reply
from backend.guardrails.safety_gate import actions_allowed, blocked_action, mark_checks
from backend.guardrails import limits
from backend.guardrails.pii import register_name, get_logger
from backend.guardrails.actions import action_reply
from backend.guardrails.grounding import DEPOSIT_MONTHS, display_fields, facts, rent_details_text, report_info
from backend.schema.contracts import SAFE_ARABIC_CONTRACT_REPLY
from backend.schema.state import ModelState
from backend.guardrails.confirmation import confirmed_create_viewing_event, is_explicit_yes, record_action_execution

load_dotenv(find_dotenv())
log = get_logger("smartsemsar.chat")       # أي سطر هنا بيتخفي منه التليفونات والأسامي

# --- صفحة الفرش بعفش المستخدم (Furniture_multi_photo_edit.py) ---
import socket
import subprocess
import functools
import http.server
import threading
from urllib.parse import quote
from pathlib import Path

FURNISH_SCRIPT = Path(__file__).resolve().parents[2] / "Furniture_multi_photo_edit.py"
FURNISH_PORT = int(os.environ.get("SMARTSEMSAR_FURNISH_PORT", "7861"))
FURNISH_URL = f"http://127.0.0.1:{FURNISH_PORT}"
import json

CHAT_HISTORY_PATH = Path(__file__).resolve().parents[2] / "data" / "checkpoints" / "chat_history.json"
UI_STATE_PATH = Path(__file__).resolve().parents[2] / "data" / "checkpoints" / "ui_session_state.json"


def _load_ui_state(thread_id: str) -> dict:
    if not thread_id or not UI_STATE_PATH.exists():
        return {}
    try:
        data = json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
        state = data.get(thread_id, {})
        return state if isinstance(state, dict) else {}
    except Exception:
        return {}


def _save_ui_state(thread_id: str, state_patch: dict):
    if not thread_id:
        return
    try:
        UI_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        if UI_STATE_PATH.exists():
            data = json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        current = data.get(thread_id) if isinstance(data.get(thread_id), dict) else {}
        current.update(state_patch)
        data[thread_id] = current
        UI_STATE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as ex:
        log.error("Failed to persist UI session state: %s", ex)


def prop_field(prop, *names, default=None):
    """قيمة من بيانات الشقة، سواء كانت dict أو PropertyItem (أول اسم ليه قيمة)"""
    for name in names:
        value = prop.get(name) if isinstance(prop, dict) else getattr(prop, name, None)
        if value not in (None, "") and value == value:      # value == value: مش NaN
            return value
    return default


def _reset_property_session_state(new_prop_id=None, thread_id: str | None = None):
    """تصفير الحالات المرتبطة بالشقة السابقة عند اختيار شقة أخرى أو الرجوع عنها."""
    if new_prop_id is not None:
        st.session_state["selected_property_id"] = new_prop_id
    else:
        st.session_state.pop("selected_property_id", None)
    st.session_state.pop("report_sent", None)
    st.session_state.pop("show_telegram_report_box", None)
    st.session_state.pop("show_installment_plan", None)
    st.session_state.pop("show_booking_form", None)
    st.session_state.pop("explicit_chat_confirmed_action", None)
    st.session_state["awaiting_chat_confirmation"] = None
    tid = thread_id or st.session_state.get("thread_id")
    if tid:
        _save_ui_state(tid, {"selected_property_id": st.session_state.get("selected_property_id")})


# --- الجولات الـ 3D بتتعرض من سيرفر صغير، فالصفحة (لحد 6 ميجا) مش بتتبعت للمتصفح مع كل ضغطة ---
MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"
MODELS_PORT = int(os.environ.get("SMARTSEMSAR_MODELS_PORT", "7862"))
VOICE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_calls"     # تسجيلات المستخدم من الشات
DOWN_PAYMENT_PERCENT = 15      # مقدم التمليك (من سعر الشقة)؛ الباقي بيتقسط على المدة اللي العميل يختارها
# DEPOSIT_MONTHS (تأمين الإيجار: إيجار شهرين مقدم) في backend/guardrails/grounding.py، نفس الرقم اللي الـ check بيستخدمه
VOICE_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def start_models_server():
    """بيشغل السيرفر مرة واحدة بس طول ما Streamlit شغال"""
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    handler = functools.partial(Quiet, directory=str(MODELS_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", MODELS_PORT), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def walkthrough_url(path):
    """لينك الجولة؛ ?t= بيتغير لما الملف يتبني من جديد، فالمتصفح بيجيب النسخة الجديدة.
    None لو الملف مش في data/models (السيرفر مش بيشوف غيره)"""
    path = Path(path).resolve()
    if path.parent != MODELS_DIR:
        return None
    start_models_server()
    return f"http://127.0.0.1:{MODELS_PORT}/{quote(path.name)}?t={int(path.stat().st_mtime)}"


def furnish_app_ready():
    """صفحة الفرش شغالة؟ (حد بيرد على البورت بتاعها)"""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", FURNISH_PORT)) == 0


def start_furnish_app():
    """بيشغل صفحة الفرش في الخلفية مرة واحدة بس، واللوج بيتكتب في out/_furnish_app.log"""
    if furnish_app_ready():
        return
    proc = st.session_state.get("furnish_proc")
    if proc is not None and proc.poll() is None:      # لسه بتقوم
        return
    log_file = FURNISH_SCRIPT.parent / "out" / "_furnish_app.log"
    log_file.parent.mkdir(exist_ok=True)
    st.session_state["furnish_proc"] = subprocess.Popen(
        [sys.executable, str(FURNISH_SCRIPT), "--from-app"], cwd=FURNISH_SCRIPT.parent,
        stdout=open(log_file, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def open_property_3d(orchestrator, config, property_id):
    """زرار "معاينة ثلاثية الأبعاد": لو الجراف واقف مستني اختيار (select_property) نكمله بالـ id،
    ولو البحث خلص عند match_properties (مفيش حد مستني) نسجل الاختيار كأنه طالع من select_property
    فالجراف يكمل على staging_3d على طول"""
    state = orchestrator.get_state(config)
    if state.tasks and any(task.interrupts for task in state.tasks):
        payload = Command(resume=property_id)
    else:
        from backend.agents.matching_node import property_item_by_id
        orchestrator.update_state(config, {
            "selected_property_id": str(property_id),
            "selected_property": property_item_by_id(property_id),
            "current_stage": "property_selected",
        }, as_node="select_property")
        payload = None
    for _ in orchestrator.stream(payload, config=config):
        pass


DEAL_NOTES = {  # الملحوظة بتتبني من اللي في الداتا (available_deal_types من خدمة البحث)
    ("rent",): "وكل الشقق المتاحة عندنا حالياً إيجار.",
    ("buy",): "وكل الشقق المتاحة عندنا حالياً تمليك.",
    ("buy", "rent"): "والنتايج فيها شقق إيجار وتمليك.",
}

DEGRADED_NOTICE_AR = (
    "⚠️ نواجه حالياً ضغطاً أو توقفاً مؤقتاً في نماذج الذكاء الاصطناعي. "
    "تم التحويل تلقائياً إلى البحث بالخصائص والفلاتر المتاحة، وتم إيقاف أي إجراءات "
    "(مثل حجز المواعيد أو إرسال التقارير) مؤقتاً لحين عودة الخدمة."
)


def _run_filter_only_search(query_text: str = ""):
    """بحث بالخصائص والفلاتر المتاحة فقط بدون الاعتماد على LLM."""
    try:
        from backend.agents.matching_node import Property_matching_service
        res = Property_matching_service.search_properties(Purpose="general_browse")
        if isinstance(res, dict):
            return res.get("properties") or []
        return res or []
    except Exception as exc:
        log.error("Filter-only fallback search error: %s", exc)
        return []


def _load_thread_messages(thread_id: str):
    if not thread_id or not CHAT_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
        msgs = data.get(thread_id, [])
        return msgs if isinstance(msgs, list) else []
    except Exception:
        return []


def _save_thread_messages(thread_id: str, messages: list):
    if not thread_id:
        return
    try:
        CHAT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        if CHAT_HISTORY_PATH.exists():
            data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        data[thread_id] = list(messages)
        CHAT_HISTORY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as ex:
        log.error("Failed to persist chat history: %s", ex)


def _append_chat_message(thread_id: str, role: str, content: str):
    if not content:
        return
    st.session_state.setdefault("messages", [])
    st.session_state.messages.append({"role": role, "content": content})
    _save_thread_messages(thread_id, st.session_state.messages)


def _block_if_model_degraded(action_label_ar: str) -> bool:
    """يرجع True لو الإجراء ممنوع بسبب عطل الموديلات ويعرض رسالة عربية واضحة."""
    if st.session_state.get("model_degraded"):
        msg = (
            f"⚠️ تم إيقاف ({action_label_ar}) مؤقتاً لأن نماذج الذكاء الاصطناعي غير متاحة حالياً. "
            "يمكنك الاستمرار في تصفح العقارات المتاحة بالخصائص فقط بدون تنفيذ أي إجراءات."
        )
        st.warning(msg)
        _append_chat_message(st.session_state.get("thread_id", ""), "assistant", msg)
        return True
    return False


def client_reply(text):
    """R4.2.5: آخر فحص قبل ما الرد يوصل للعميل (مفيش prompt ولا stack trace ولا بيانات عميل تاني)"""
    own = " ".join(m["content"] for m in st.session_state.get("messages", []) if m.get("role") == "user")
    return safe_reply(text, own_text=own)


def results_reply(values):
    """رد البوت بعد البحث: لو في رد آمن أو fallback نعرضه مباشرة، وإلا نعرض ملخص النتايج"""
    if values.get("error_message"):
        return values.get("agent_response") or SAFE_ARABIC_CONTRACT_REPLY
    if values.get("macro_intent") == "general_browse":
        return "دي كل الشقق المتاحة عندنا 👇 دوس «معاينة ثلاثية الأبعاد» على اللي تعجبك."
    found = values.get("top_properties") or []
    reqs = values.get("customer_reqs")
    deals = sorted(values.get("available_deal_types") or [])          # إيجار / تمليك حسب الداتا
    if found:
        reply = f"لقيتلك {len(found)} شقق مطابقة لطلبك 👇 دوس «معاينة ثلاثية الأبعاد» على اللي تعجبك."
        note = DEAL_NOTES.get(tuple(deals))
        if note and getattr(reqs, "deal_type", None) in (None, "unknown"):   # مقالش إيجار ولا تمليك: مخمناش، بس بنوضح المتاح
            reply += "\nملحوظة: مقولتليش إيجار ولا تمليك، " + note
        return reply
    if getattr(reqs, "deal_type", None) == "buy" and deals == ["rent"]:
        return "حالياً كل الشقق المتاحة عندنا إيجار بس، مفيش شقق تمليك. تحب أدورلك على إيجار بنفس المواصفات؟"
    asked = []
    if getattr(reqs, "location", None):
        asked.append(reqs.location)
    if getattr(reqs, "bedrooms", None):
        asked.append(f"{reqs.bedrooms} غرف")
    if getattr(reqs, "area_sqm", None):
        asked.append(f"{reqs.area_sqm:,.0f} متر")
    if getattr(reqs, "budget_min", None):
        asked.append(f"من {reqs.budget_min:,.0f} جنيه")
    if getattr(reqs, "budget_max", None):
        asked.append(f"لحد {reqs.budget_max:,.0f} جنيه")
    wanted = f" ({'، '.join(asked)})" if asked else ""
    return (f"للأسف مفيش شقة بتحقق كل طلباتك{wanted}. "
            "جرّب تغيّر حاجة واحدة، زي المساحة أو الميزانية أو المنطقة.")


def render_telegram_link():
    """صندوق ربط تليجرام: كود مؤقت -> المستخدم يفتح البوت ويدوس Start -> نتأكد من تليجرام ونحفظ الـ chat id"""
    if st.session_state.get("telegram_chat_id"):
        st.success("✅ تليجرام متربط، التقرير هيوصلك هناك.")
        return

    configured, _ = is_telegram_configured()
    if not configured:
        st.warning("⚠️ بوت تليجرام مش متظبط: حطي TELEGRAM_BOT_TOKEN في ملف .env وشغلي الأبلكيشن تاني.")
        return

    with st.container(border=True):
        st.markdown("**📲 اكتب يوزر التليجرام بتاعك عشان يوصلك تقرير الحجز**")
        with st.form("telegram_user_form", border=False):
            col_user, col_link = st.columns([3, 1], vertical_alignment="bottom")
            with col_user:
                username = st.text_input("يوزر التليجرام", placeholder="@username", label_visibility="collapsed")
            with col_link:
                linked = st.form_submit_button("ربط", use_container_width=True)
        if not linked:
            return
        res = find_chat_by_username(username)
        if res.get("success"):
            st.session_state["telegram_chat_id"] = res["chat_id"]
            send_telegram_message(res["chat_id"], "✅ تم ربط حسابك بـ Smart Semsar، تقرير الحجز هيوصلك هنا.")
            st.rerun()
        elif res.get("needs_start"):
            # قيد من تليجرام: البوت مايقدرش يكلم حد غير لما يفتحه مرة واحدة بس
            bot = res.get("bot_username")
            st.warning(f"البوت لسه مايعرفش الحساب ده. افتح @{bot} في تليجرام ودوس **Start** مرة واحدة بس، "
                       "وبعدين ارجع دوس «ربط» تاني.")
            st.link_button("افتح البوت في تليجرام", f"https://t.me/{bot}")
        else:
            st.error("❌ " + client_error("telegram link", res.get("error")))


def back_from_checkout_button():
    st.markdown("---")
    if st.button("العودة إلى المعاينة ثلاثية الأبعاد 3D", type="secondary"):
        st.session_state.show_checkout_page = False
        _save_ui_state(st.session_state.get("thread_id", ""), {"show_checkout_page": False})
        st.rerun()


def render_payment_details(price, is_rent, prop_info):
    """إيجار: الإيجار الشهري، التأمين (DEPOSIT_MONTHS شهور من الإيجار)، أول دفعة وإجمالي السنة.
    تمليك: المقدم DOWN_PAYMENT_PERCENT من السعر، والعميل بيختار يقسط الباقي على كام شهر"""
    if is_rent:
        st.markdown("### 🔑 تفاصيل الإيجار")
        st.markdown(rent_details_text(price, DEPOSIT_MONTHS))
        st.caption("الأرقام تقديرية؛ التأمين ومواعيد الدفع بتتحدد نهائي في العقد مع المالك.")
        return

    st.markdown("### 🧮 خطة التقسيط")
    down_pct = DOWN_PAYMENT_PERCENT
    st.markdown(f"**المقدم {down_pct}% من سعر الشقة:** EGP {price * down_pct / 100:,.0f}")
    months = st.selectbox("هتقسط الباقي على كام شهر؟", [12, 24, 36, 48, 60, 72, 84, 96, 108, 120], index=4,
                          format_func=lambda m: f"{m} شهر ({m // 12} سنين)" if m > 12 else "12 شهر (سنة)")
    plan = calculate_installments(price, down_payment_percent=down_pct, years=months / 12, annual_interest_rate=0.0)
    st.session_state["installment_plan"] = {**plan, "down_payment_percent": down_pct,
                                            "years": months // 12, "annual_interest_rate": 0.0}
    st.markdown(f"""
    - **المبلغ المتبقي بعد المقدم:** EGP {plan['remaining']:,.0f}
    - **القسط الشهري (على {months} شهر):** EGP {plan['monthly_installment']:,.0f} / شهرياً
    """)
    st.caption("الحساب من غير فوايد؛ خطط التقسيط الفعلية بتختلف من مطور للتاني.")


def deliver_booking_report(prop_info):
    """زر إرسال تقرير الشقة على تليجرام متاح دائماً داخل صفحة إكمال العملية (بحجز أو بدون حجز)."""
    if st.session_state.get("model_degraded"):
        st.warning("⚠️ إرسال التقارير متوقف مؤقتاً بسبب عطل في نماذج الذكاء الاصطناعي، ولم يتم إرسال أي تقرير.")
        return

    current_prop_id = str(prop_info.get("id") or prop_info.get("property_id") or "")
    sent_props = st.session_state.setdefault("sent_report_property_ids", [])
    already_sent_for_prop = bool(current_prop_id and current_prop_id in sent_props)

    booking = st.session_state.get("booking_data")
    active_booking = None
    if isinstance(booking, dict):
        booking_prop_id = str(booking.get("property_id") or "")
        if not booking_prop_id or not current_prop_id or booking_prop_id == current_prop_id:
            active_booking = booking

    if not st.session_state.get("telegram_chat_id"):
        st.info("ℹ️ اربط حساب تليجرام من الصندوق بالأعلى أولاً عشان تقدر تبعت تقرير الشقة على تليجرام.")
        return

    if already_sent_for_prop:
        st.caption("ℹ️ تم إرسال تقرير هذه الشقة على تليجرام مسبقاً في هذه الجلسة، ويمكنك إعادة إرساله في أي وقت.")

    chat_confirmed = st.session_state.pop("explicit_chat_confirmed_action", None) == "telegram_report"
    if chat_confirmed:
        st.session_state["show_telegram_report_box"] = True

    btn_label = "📩 إعادة إرسال تقرير على تليجرام" if already_sent_for_prop else "📩 إرسال تقرير على تليجرام"
    if not st.session_state.get("show_telegram_report_box", False):
        if st.button(btn_label, key=f"btn_open_tg_report_{current_prop_id}"):
            st.session_state["show_telegram_report_box"] = True
            st.rerun()
        return

    prompt_title = (
        "**📩 تم تسجيل الموعد — هل تؤكد إرسال تقرير الشقة وتفاصيل الموعد على تليجرام؟**"
        if active_booking
        else "**📩 هل تؤكد إرسال تقرير الشقة على تليجرام (بدون حجز موعد معاينة)؟**"
    )

    with st.container(border=True):
        st.markdown(prompt_title)
        report_confirm = st.text_input("اكتب «نعم» أو «yes» للتأكيد", key="report_explicit_confirm")
        btn_clicked = st.button("تأكيد إرسال التقرير على تليجرام", key="btn_confirm_send_report")

        if btn_clicked or chat_confirmed:
            from backend.guardrails.confirmation import is_explicit_yes, record_action_execution

            effective_confirm = "نعم" if chat_confirmed else report_confirm
            if not is_explicit_yes(effective_confirm):
                record_action_execution(
                    action_name="send_property_report",
                    session_id=st.session_state.thread_id,
                    executed=False,
                    metadata={"reason": "missing_explicit_yes_ui"},
                )
                st.warning("⚠️ اكتب «نعم» أو «yes» أولاً لتأكيد إرسال التقرير.")
                return

            ok, msg = send_report_to_telegram(prop_info, booking_data=active_booking)
            record_action_execution(
                action_name="send_property_report",
                session_id=st.session_state.thread_id,
                executed=ok,
                metadata={
                    "property_id": current_prop_id,
                    "has_booking": bool(active_booking),
                    "resend": already_sent_for_prop,
                },
            )
            if ok:
                if current_prop_id and current_prop_id not in sent_props:
                    sent_props.append(current_prop_id)
                st.session_state["report_sent"] = True
                st.session_state["show_telegram_report_box"] = False
                st.session_state["awaiting_chat_confirmation"] = None
            (st.success if ok else st.warning)(msg)


def send_report_to_telegram(prop_info, booking_data=None):
    """بيبعت تقرير الشقة (ومعاه ميعاد المعاينة لو اتحجز) لتليجرام العميل. بيرجع (نجح؟, رسالة للعرض)"""
    if st.session_state.get("model_degraded"):
        return False, "⚠️ إرسال التقارير متوقف مؤقتاً بسبب عطل في نماذج الذكاء الاصطناعي، ولم يتم إرسال أي تقرير."

    chat_id = st.session_state.get("telegram_chat_id")
    if not chat_id:
        return False, "⚠️ اربط حسابك على تليجرام الأول (فوق) عشان التقرير يتبعتلك."
    refusal = blocked_action("send_property_report", st.session_state.get("thread_id"))   # R4.2.3
    if refusal:
        return False, refusal["error"]

    current_prop_id = str(prop_info.get("id") or prop_info.get("property_id") or "")
    candidate_booking = booking_data if isinstance(booking_data, dict) else st.session_state.get("booking_data")
    effective_booking = None
    if isinstance(candidate_booking, dict):
        booking_prop_id = str(candidate_booking.get("property_id") or "")
        if not booking_prop_id or not current_prop_id or booking_prop_id == current_prop_id:
            effective_booking = candidate_booking

    res = send_property_report(
        chat_id=chat_id,
        property_info=prop_info,
        customer_name=st.session_state.get("customer_name") or "Valued Customer",
        installment_plan=st.session_state.get("installment_plan") if prop_info.get("deal_type") == "buy" else None,
        booking_data=effective_booking,
    )
    return res.get("success") is True, action_reply("telegram_report", res)


def render_chat_flow():
    # --- تخصيص الـ CSS لترتيب السايدبار وجمال الواجهة بستايل ذهبي فخم ---
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;900&display=swap');

            /* 1. اتجاه الصفحة والخط العام */
            html, body, [data-testid="stAppViewContainer"] {
                direction: rtl;
                text-align: right;
                font-family: 'Tajawal', sans-serif !important;
            }

            /* خلفية التطبيق العامة بدرجة دافئة هادئة */
            [data-testid="stAppViewContainer"] {
                background: linear-gradient(135deg, #fbf9f5 0%, #f4ede2 100%);
            }
            /* الكلام غامق على الخلفية الفاتحة حتى لو المتصفح على الـ dark mode */
            [data-testid="stMain"], [data-testid="stMain"] h1, [data-testid="stMain"] h2,
            [data-testid="stMain"] h3, [data-testid="stMain"] p, [data-testid="stMain"] li,
            [data-testid="stMain"] label {
                color: #2c2c2c;
            }

            /* 2. تصميم السايدبار الشيك والراقي */
            section[data-testid="stSidebar"] {
                background-color: #ffffff !important;
                border-left: 1px solid #e8dec8 !important;
            }

            section[data-testid="stSidebar"] > div:first-child {
                display: flex;
                flex-direction: column;
                height: 100vh;
                position: relative;
                padding-top: 3.5rem !important;
                padding-bottom: 0px !important;
                overflow: hidden !important;
            }

            /* اسم البرنامج فوق، وخانة الكتابة والتسجيل تحت: خلفية ذهبي فاتح عشان يبانوا منفصلين عن الشات */
            .st-key-sb_header, .st-key-sb_footer {
                background: linear-gradient(135deg, #f8eed8 0%, #efdcb2 100%);
                border: 1px solid #e2cb98;
                border-radius: 16px;
                padding: 10px 12px;
                box-shadow: 0 2px 10px rgba(170, 119, 28, 0.10);
            }
            .st-key-sb_footer [data-testid="stForm"] {
                background: #fffdf8;
                border-color: #e2cb98;
            }
            .st-key-sb_footer [data-testid="stAudioInput"] > div {
                background: #fffdf8;
                border-radius: 12px;
            }

            /* 3. ضبط مساحة الصفحة الرئيسية على الشمال */
            div[data-testid="stAppViewContainer"] > section:nth-child(2) {
                margin-right: 21rem !important;
                margin-left: 0 !important;
            }

            /* 4. تصميم رسائل العميل بلمسة أنيقة */
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
                background-color: #fffdf9 !important;
                border: 1px solid #e8dec8 !important;
                border-radius: 16px 16px 4px 16px !important;
                padding: 12px;
                margin-bottom: 8px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
            }

            /* 5. تصميم رسائل المساعد */
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
                background-color: #f7f3eb !important;
                border: 1px solid #dfd2bc !important;
                border-radius: 16px 16px 16px 4px !important;
                padding: 12px;
                margin-bottom: 8px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
            }

            /* تنسيق أزرار المعاينة الذهبية */
            .stButton > button {
                background: linear-gradient(135deg, #d4af37 0%, #aa771c 100%) !important;
                color: #ffffff !important;
                font-weight: 700 !important;
                border-radius: 10px !important;
                border: none !important;
                padding: 8px 16px !important;
                box-shadow: 0 4px 15px rgba(212, 175, 55, 0.3) !important;
                transition: all 0.3s ease !important;
            }
            .stButton > button:hover {
                background: linear-gradient(135deg, #e6c547, #bc8420) !important;
                box-shadow: 0 6px 20px rgba(212, 175, 55, 0.5) !important;
                transform: translateY(-2px);
            }
        </style>
    """, unsafe_allow_html=True)

    # 1. تحميل الجراف
    @st.cache_resource
    def load_orchestrator():
        from backend.agents.semsar_graph import the_Orchestrator
        return the_Orchestrator

    try:
        the_Orchestrator = load_orchestrator()
    except Exception as e:
        log.error("Failed to load orchestrator: %s", e)
        st.markdown(SAFE_ARABIC_CONTRACT_REPLY)
        st.stop()

    @st.cache_resource
    def warm_local_guard():
        warm_up_local_guard()       # R4.2.2: الموديل المحلي يبقى جاهز لو Groq وقع (مرة واحدة لكل سيرفر)
        return True
    warm_local_guard()

    # تثبيت thread_id في الـ URL عشان الجلسة ترجع من SQLite بعد أي restart أو refresh
    # R4.3.2: بس UUID عشوائي اتعمل هنا؛ اسم متخمّن ("1"، "persist_thread_102") مبيفتحش جلسة حد تاني
    from backend.guardrails.isolation import valid_session_id
    url_tid = st.query_params.get("thread_id")
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = url_tid if valid_session_id(url_tid) else str(uuid.uuid4())
    if st.query_params.get("thread_id") != st.session_state.thread_id:
        st.query_params["thread_id"] = st.session_state.thread_id

    def add_msg(role: str, content: str):
        _append_chat_message(st.session_state.thread_id, role, content)

    if "messages" not in st.session_state:
        st.session_state.messages = _load_thread_messages(st.session_state.thread_id)

    if "browse_page" not in st.session_state:
        st.session_state.browse_page = 0

    saved_ui = _load_ui_state(st.session_state.thread_id)
    if "show_checkout_page" not in st.session_state:
        st.session_state.show_checkout_page = bool(saved_ui.get("show_checkout_page", False))
    if "selected_property_id" not in st.session_state and saved_ui.get("selected_property_id") is not None:
        st.session_state["selected_property_id"] = saved_ui.get("selected_property_id")

    config = build_graph_config(st.session_state.thread_id)

    # قراءة الحالة المحفوظة في SQLite قبل رسم السايدبار
    current_state = the_Orchestrator.get_state(config)
    graph_values = current_state.values if hasattr(current_state, "values") else {}
    macro_intent = graph_values.get("macro_intent", None)

    # لو السيرفر اتقفل واتفتح تاني، نستعيد رسالة تلخيص من الـ checkpoint المحفوظ
    if not st.session_state.messages and graph_values and not st.session_state.get("_restored_notice"):
        st.session_state["_restored_notice"] = True
        if current_state.tasks and any(task.interrupts for task in current_state.tasks):
            interrupt_payload = current_state.tasks[0].interrupts[0].value
            if isinstance(interrupt_payload, dict) and interrupt_payload.get("message"):
                add_msg("assistant", interrupt_payload["message"])
            elif isinstance(interrupt_payload, str) and interrupt_payload:
                add_msg("assistant", interrupt_payload)
        elif graph_values.get("top_properties") or graph_values.get("macro_intent") == "general_browse":
            add_msg("assistant", results_reply(graph_values))

    # ==================== 📱 الـ SIDEBAR ====================
    with st.sidebar:
        with st.container(key="sb_header"):      # اسم البرنامج و➕: لون مختلف عن الشات
            col_title, col_btn = st.columns([3, 1], vertical_alignment="center")
            with col_title:
                st.markdown("<h3 style='color: #aa771c; margin:0; font-weight: 700;'>Smart Semsar</h3>", unsafe_allow_html=True)
            with col_btn:
                st.markdown("""
                    <style>
                    div[data-testid="stSidebar"] button[kind="primary"] {
                        background: linear-gradient(135deg, #d4af37 0%, #aa771c 100%) !important;
                        color: white !important;
                        border: 1px solid rgba(255, 255, 255, 0.4) !important;
                        border-radius: 12px !important;
                        box-shadow: 0 4px 15px rgba(212, 175, 55, 0.3) !important;
                        font-weight: bold !important;
                    }
                    div[data-testid="stSidebar"] button[kind="primary"]:hover {
                        background: linear-gradient(135deg, #e6c547, #bc8420) !important;
                        transform: translateY(-2px);
                        box-shadow: 0 6px 20px rgba(212, 175, 55, 0.5) !important;
                    }
                    </style>
                """, unsafe_allow_html=True)

                if st.button("➕", help="بحث عقاري جديد", type="primary"):
                    new_tid = str(uuid.uuid4())
                    st.session_state.messages = []
                    _save_thread_messages(new_tid, [])
                    _save_ui_state(new_tid, {"show_checkout_page": False, "selected_property_id": None})
                    st.session_state.thread_id = new_tid
                    st.query_params["thread_id"] = new_tid
                    st.session_state.pop("_restored_notice", None)
                    st.session_state.browse_page = 0
                    st.session_state.show_checkout_page = False
                    st.session_state.pop("selected_property_id", None)
                    st.session_state.pop("booking_data", None)
                    st.session_state.pop("report_sent", None)
                    st.session_state.pop("sent_report_property_ids", None)
                    st.session_state.pop("show_telegram_report_box", None)
                    st.session_state.pop("show_furnish_page", None)
                    st.session_state.pop("model_degraded", None)
                    st.session_state.pop("fallback_properties", None)
                    st.session_state.show_installment_plan = False
                    st.rerun()

        # عرض الرسائل بانتظام
        chat_container = st.container(height=400)      # سايب مكان لزرار التسجيل تحت
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        with st.container(key="sb_footer"):      # خانة الكتابة والتسجيل: لون مختلف عن الشات
            # صندوق إدخال الرسائل
            with st.form(key="chat_form", clear_on_submit=True):
                col_input, col_btn_send = st.columns([4, 1])
                with col_input:
                    user_query = st.text_input("اكتب طلبك", placeholder="اكتب طلبك هنا...", label_visibility="collapsed")
                with col_btn_send:
                    submit_button = st.form_submit_button("إرسال", use_container_width=True)

            # أو سجّل طلبك بصوتك: التسجيل بيتحول لنص ويمشي زي الكلام المكتوب بالظبط
            # (المفتاح بيتغير بعد كل تسجيل، فالتسجيل القديم مش بيتبعت تاني مع كل rerun)
            st.session_state.setdefault("voice_key", 0)
            voice_note = st.audio_input("سجّل طلبك بصوتك", key=f"voice_{st.session_state.voice_key}",
                                        label_visibility="collapsed")

    voice_conf = None          # R4.2.6: ثقة تفريغ التسجيل، بتروح للجراف عشان يأكد لو مش متأكد
    if voice_note is not None:
        st.session_state.voice_key += 1
        audio_limit = limits.check_audio(limits.wav_seconds(voice_note.getvalue()), "voice")   # R4.3.4
        if not audio_limit.ok:
            st.warning(audio_limit.message)
            st.stop()
        voice_path = VOICE_DIR / f"voice_{uuid.uuid4().hex[:8]}.wav"
        voice_path.write_bytes(voice_note.getvalue())
        with st.spinner("جاري تحويل التسجيل لنص..."):
            try:
                from backend.services.user_input_text import transcribe_voice_note_scored
                voice_text, voice_conf = transcribe_voice_note_scored(str(voice_path))
            except Exception as ex:
                voice_text = ""
                log.error("Voice transcription failed: %s", ex)
                add_msg("assistant", SAFE_ARABIC_CONTRACT_REPLY)
        if voice_text:
            user_query, submit_button = voice_text, True
        else:
            st.warning("⚠️ مسمعناش كلام واضح في التسجيل، جرّب تاني.")

    # ==================== 🖥️ MAIN AREA ====================
    if submit_button and user_query:
        # R4.3.4: رسالة طويلة أوي أو جلسة بتغرّق البوت: الرسالة متوصلش للموديل خالص (مفيش تكلفة)
        used = limits.check_message(user_query)
        if used.ok:
            used = limits.register_turn(st.session_state.thread_id, user_query)
        if not used.ok:
            add_msg("user", user_query[:300] + ("…" if len(user_query) > 300 else ""))
            add_msg("assistant", used.message)
            st.rerun()
        add_msg("user", user_query)
        st.session_state.show_checkout_page = False
        _save_ui_state(st.session_state.thread_id, {"show_checkout_page": False})
        if st.session_state.get("awaiting_chat_confirmation") in ("booking", "telegram_report"):
            pending_action = st.session_state.get("awaiting_chat_confirmation")
            if not is_explicit_yes(user_query):
                msg = "⚠️ لازم تأكدي الأول بكتابة «نعم» أو «yes» في الشات عشان نكمل التنفيذ."
                add_msg("assistant", msg)
                st.session_state.show_checkout_page = True
                _save_ui_state(st.session_state.thread_id, {"show_checkout_page": True})
                st.rerun()

            st.session_state["explicit_chat_confirmed_action"] = pending_action
            st.session_state["awaiting_chat_confirmation"] = None
            st.session_state.show_checkout_page = True
            _save_ui_state(st.session_state.thread_id, {"show_checkout_page": True})
            msg = "✅ تم تسجيل تأكيدك، جاري إتمام العملية..."
            add_msg("assistant", msg)
            st.rerun()

        # Guardrail: هجوم أو طلب بيانات عميل تاني أو كلام برّه العقارات بيترد عليه من غير ما يوصل للجراف.
        # بيتفحص مع آخر رسايل العميل اللي عدّت (هجمات على كذا رسالة، R4.2.1). وقت ما البوت مستني رد على سؤال
        # ("إيجار ولا تمليك؟")، الردود القصيرة بتعدي على القواعد بس والطويلة بتتفحص بالموديل كمان.
        awaiting_answer = bool(current_state.tasks and any(task.interrupts for task in current_state.tasks))
        guard_history = st.session_state.setdefault("guard_history", [])
        from backend.live_alerts import record_turn          # R4.4.3 live alerts
        turn_t0 = time.time()
        llm_guard_on = os.getenv("SMARTSEMSAR_LLM_GUARD", "1") == "1"
        guard = check_conversation(user_query, history=guard_history, awaiting_answer=awaiting_answer,
                                   use_llm=llm_guard_on)
        # R4.2.3: لو الفحص بالموديل مقفول أو ولا موديل قدر يفحص الرسالة، الحجز والتقرير بيتقفلوا.
        # الرد القصير ("نعم") مبيتفحصش بالموديل، فمبيفتحش الـ actions تاني.
        if not llm_guard_on:
            mark_checks(st.session_state.thread_id, ok=False)
        elif guard.llm_attempted:
            mark_checks(st.session_state.thread_id, ok=guard.llm_checked)
        st.session_state["guard_degraded"] = not actions_allowed(st.session_state.thread_id)
        if guard.blocked:
            log.info("guard blocked message (%s): %s", guard.category, user_query)
            record_turn(time.time() - turn_t0, blocked=True)
            add_msg("assistant", guard.reply)
            st.rerun()
        guard_history.append(user_query)

        with st.spinner("جاري المعالجة والبحث..."):
            try:
                if current_state.tasks and any(task.interrupts for task in current_state.tasks):
                    execution_input = Command(resume=user_query)
                else:
                    execution_input = {
                        "session_id": st.session_state.thread_id,
                        "user_input_type": "text",
                        "user_query": user_query,
                        "user_text": user_query,
                        "guard_prechecked": user_query,    # الشاشة فحصتها فوق؛ الـ input_guard node مش هيفحص تاني
                        "asr_confidence": voice_conf,      # None للكلام المكتوب
                    }

                from langchain_core.tracers.context import collect_runs
                from backend.agents.structured_llm import consume_models_down

                consume_models_down()                      # clear any flag left from an earlier turn
                with collect_runs() as cb:
                    for _ in the_Orchestrator.stream(execution_input, config=config):
                        pass

                    # طباعة رابط الـ Trace في التيرمنال فوراً
                    if cb.traced_runs:
                        for run in cb.traced_runs:
                            trace_url = f"https://smith.langchain.com/runs/{run.id}"
                            print(f"🔗 LangSmith Trace Link: {trace_url}")

                if consume_models_down():                  # R4.1.6: Groq and Gemini both failed -> degraded mode below
                    raise RuntimeError("Groq and Gemini both unavailable")
                st.session_state.pop("model_degraded", None)   # the models answered again
                st.session_state.pop("fallback_properties", None)
                record_turn(time.time() - turn_t0)

                updated_state = the_Orchestrator.get_state(config)
                if updated_state.tasks and any(task.interrupts for task in updated_state.tasks):
                    interrupt_payload = updated_state.tasks[0].interrupts[0].value
                    if not (isinstance(interrupt_payload, dict) and interrupt_payload.get("type") in ["property_selection", "general_browse"]):
                        interrupt_msg = str(interrupt_payload) if not isinstance(interrupt_payload, dict) else interrupt_payload.get("message", "")
                        if interrupt_msg:
                            add_msg("assistant", client_reply(interrupt_msg))
                else:
                    upd_vals = updated_state.values if hasattr(updated_state, "values") else {}
                    if upd_vals.get("guard_blocked"):
                        add_msg("assistant", client_reply(upd_vals.get("agent_response") or ""))
                        st.rerun()
                    if upd_vals.get("macro_intent") in ("general_browse", "search_by_reqs", "recommendation"):
                        _reset_property_session_state(None, st.session_state.thread_id)
                        try:
                            the_Orchestrator.update_state(config, {
                                "model_state": ModelState(),
                                "selected_property_id": None,
                            })
                        except Exception as reset_ex:
                            log.error("Failed to clear stale 3D state on new search: %s", reset_ex)
                    add_msg("assistant", client_reply(results_reply(upd_vals)))

                st.rerun()
            except Exception as ex:
                log.error("Orchestrator stream error: %s", ex)
                record_turn(time.time() - turn_t0, error=True)
                st.session_state["model_degraded"] = True
                mark_checks(st.session_state.thread_id, ok=False)   # R4.2.3: الحجز والتقرير يتقفلوا في الـ backend كمان
                fallback_props = _run_filter_only_search(user_query)
                st.session_state["fallback_properties"] = fallback_props
                count_note = (
                    f"\n\nتم عرض {len(fallback_props)} عقاراً متاحاً عبر البحث بالخصائص فقط."
                    if fallback_props
                    else "\n\nلا توجد نتائج متاحة حالياً عبر البحث بالخصائص."
                )
                add_msg("assistant", f"{DEGRADED_NOTICE_AR}{count_note}")
                st.rerun()

    def extract_all_properties():
        if current_state.tasks and any(task.interrupts for task in current_state.tasks):
            int_val = current_state.tasks[0].interrupts[0].value
            if isinstance(int_val, dict) and int_val.get("properties"):
                return int_val.get("properties")

        from_graph = graph_values.get("top_properties") or graph_values.get("properties") or graph_values.get("filtered_properties")
        if from_graph:
            return from_graph

        # وقت عطل الموديلات (1.6): نرجّع نتايج الفلاتر المتاحة فوراً بدون الاعتماد على LLM
        if st.session_state.get("model_degraded"):
            cached = st.session_state.get("fallback_properties")
            if cached:
                return cached
            return _run_filter_only_search()

        # كل الشقق بتتعرض في التصفح العام بس؛ البحث اللي ملوش نتايج بيفضل فاضي (مش بيعرض كل الداتا)
        if macro_intent != "general_browse":
            selected = graph_values.get("selected_property")
            return [selected] if selected else []

        try:
            from backend.agents.matching_node import Property_matching_service
            return Property_matching_service.search_properties(Purpose="general_browse")["properties"]
        except Exception:
            return []

    all_props = extract_all_properties()
    has_interrupt = current_state.tasks and any(task.interrupts for task in current_state.tasks)
    # البوت سأل سؤال (المواصفات، إيجار ولا تمليك) ومستني الرد: الشقق متظهرش لحد ما يرد
    interrupt_value = current_state.tasks[0].interrupts[0].value if has_interrupt else None
    waiting_for_answer = has_interrupt and not (isinstance(interrupt_value, dict) and interrupt_value.get("properties"))
    model_state = graph_values.get("model_state")

    session_prop_id = st.session_state.get("selected_property_id")
    graph_prop_id = (
        graph_values.get("selected_property_id")
        or graph_values.get("property_id")
        or graph_values.get("current_property_id")
    )
    propID = session_prop_id if session_prop_id not in (None, "") else graph_prop_id

    # ----------------------------------------------------
    # صفحة إكمال العملية (Checkout / Action Hub)
    # ----------------------------------------------------
    if st.session_state.get("show_checkout_page", False):
        st.markdown("## 📋 إكمال عملية الحجز والمعاينة")
        st.markdown("---")

        current_prop = None
        for p in all_props:
            p_id = prop_field(p, 'property_id', 'id')
            if str(p_id) == str(propID):
                current_prop = p
                break

        if current_prop is None:
            st.warning("⚠️ مش لاقي بيانات الشقة دي. ارجع للنتايج واختار شقة تانية.")
            back_from_checkout_button()
            return
        card = display_fields(current_prop)
        p_price = facts(current_prop)["price"]

        deal_type = getattr(graph_values.get("customer_reqs"), "deal_type", None)
        is_rent = deal_type != "buy"
        price_label = "الإيجار الشهري" if is_rent else "السعر الإجمالي"

        st.markdown(f"""
            <div style="
                background: #ffffff;
                border: 1px solid #e8dec8;
                border-radius: 16px;
                padding: 24px;
                margin-bottom: 24px;
                box-shadow: 0 4px 15px rgba(180, 150, 100, 0.05);
            ">
                <h3 style="color: #aa771c; margin-top:0;">{card['title']} (#{card['id']})</h3>
                <p><b>الموقع:</b> {card['location']} &nbsp;|&nbsp; <b>المساحة:</b> {card['area']} متر مربع &nbsp;|&nbsp; <b>عدد الغرف:</b> {card['bedrooms']}</p>
                <h4 style="color: #2c2c2c;">{price_label}: {card['price']}</h4>
            </div>
        """, unsafe_allow_html=True)

        if p_price is None:
            st.warning("⚠️ سعر الشقة دي مش موجود في البيانات، فمش هنقدر نحسب الدفعات أو نبعت تقرير.")
            back_from_checkout_button()
            return
        prop_info = report_info(current_prop, is_rent, DEPOSIT_MONTHS)
        prop_info.setdefault("id", str(prop_field(current_prop, "property_id", "id", default=propID or "")))

        render_telegram_link()
        deliver_booking_report(prop_info)

        st.markdown("### اختر الإجراء المطلوب:")

        col_btn1, col_btn2 = st.columns(2)

        with col_btn1:
            if st.button("1- تفاصيل الإيجار والتأمين" if is_rent else "1- خطة التقسيط", use_container_width=True):
                st.session_state["show_installment_plan"] = True

        with col_btn2:
            if st.button("2- حجز موعد معاينة", use_container_width=True):
                if _block_if_model_degraded("حجز موعد المعاينة"):
                    st.session_state["show_booking_form"] = False
                    return
                cal_ok, cal_reason = is_google_calendar_configured()
                cal_auth = is_google_calendar_authenticated()
                if not cal_ok or not cal_auth:
                    st.session_state["calendar_needs_link"] = True
                    st.session_state["show_booking_form"] = False
                    chat_msg = "⚠️ تقويم Google Calendar مش مربوط بحسابك لسه. لازم تربطي الحساب الأول قبل حجز الموعد."
                    add_msg("assistant", chat_msg)
                else:
                    st.session_state["calendar_needs_link"] = False
                    st.session_state["show_booking_form"] = not st.session_state.get("show_booking_form", False)

        if st.session_state.get("calendar_needs_link"):
            with st.container(border=True):
                st.warning("⚠️ يلزم ربط حساب Google Calendar أولاً قبل تحديد موعد المعاينة.")
                if st.button("🔗 ربط حساب Google Calendar الآن", key="btn_link_gcal"):
                    ok_auth, auth_msg = authorize_google_calendar(interactive=True)
                    if ok_auth:
                        st.success(f"✅ {auth_msg}")
                        st.session_state["calendar_needs_link"] = False
                        st.session_state["show_booking_form"] = True
                        add_msg("assistant", "✅ تم ربط Google Calendar بنجاح. تقدري دلوقتي تحددي الموعد وتأكدي بـ «نعم».")
                        st.rerun()
                    else:
                        st.error("❌ " + client_error("google calendar auth", auth_msg))

        if st.session_state.get("show_booking_form", False):
            st.markdown("---")
            st.markdown("### 📅 تحديد موعد المعاينة على Google Calendar")

            col_date, col_time = st.columns(2)
            with col_date:
                booking_date = st.date_input("اختر تاريخ المعاينة", min_value=datetime.date.today())
            with col_time:
                booking_time = st.time_input("اختر وقت المعاينة", value=datetime.time(14, 0))

            cust_name = st.text_input("اسم العميل", value=st.session_state.get("customer_name", ""))
            cust_phone = st.text_input("رقم الهاتف", value="01000000000")
            booking_notes = st.text_area("ملاحظات إضافية للمعاينة", value="معاينة الشقة مع السمسار")
            booking_confirm = st.text_input(
                "لتأكيد الحجز نهائياً اكتب «نعم» أو «yes» (أو اكتبيها في الشات)",
                placeholder="نعم",
                key="booking_explicit_confirm",
            )

            chat_confirmed = st.session_state.pop("explicit_chat_confirmed_action", None) == "booking"
            effective_confirm = "نعم" if chat_confirmed else booking_confirm

            if st.button("تأكيد الحجز والإضافة للتقويم 🚀", type="primary") or chat_confirmed:
                if _block_if_model_degraded("حجز موعد المعاينة"):
                    st.session_state["show_booking_form"] = False
                    return
                if not is_explicit_yes(effective_confirm):
                    st.session_state["awaiting_chat_confirmation"] = "booking"
                    warn_txt = "⚠️ لازم تأكدي حجز الموعد الأول بكتابة «نعم» أو «yes» في الشات أو في خانة التأكيد قبل الإضافة للتقويم."
                    st.warning(warn_txt)
                    add_msg("assistant", warn_txt)
                else:
                    if not is_google_calendar_authenticated():
                        st.session_state["calendar_needs_link"] = True
                        st.session_state["show_booking_form"] = False
                        link_txt = "⚠️ حساب Google Calendar غير مربوط؛ اربطي الحساب الأول لإتمام الحجز."
                        st.error(link_txt)
                        add_msg("assistant", link_txt)
                    else:
                        if cust_name.strip():
                            st.session_state["customer_name"] = cust_name.strip()
                        register_name(cust_name)
                        with st.spinner("جاري إنشاء الموعد على Google Calendar..."):
                            if _block_if_model_degraded("تأكيد وإضافة الموعد للتقويم"):
                                return
                            res = confirmed_create_viewing_event(
                                create_event_fn=create_viewing_event,
                                confirmation_reply=effective_confirm,
                                session_id=st.session_state.thread_id,
                                property_info=prop_info,
                                customer_name=cust_name,
                                customer_phone=cust_phone,
                                appointment_date=booking_date.isoformat(),
                                appointment_time=booking_time.strftime("%H:%M"),
                                notes=booking_notes,
                            )

                            if res.get("success") is True:
                                ok_msg = action_reply("booking", res)
                                st.success(ok_msg)
                                add_msg("assistant", ok_msg)
                                if res.get("html_link"):
                                    st.markdown(f"[🔗 عرض الموعد في تقويم جوجل]({res.get('html_link')})")
                                st.session_state["show_booking_form"] = False

                                st.session_state["booking_data"] = {
                                    "property_id": str(propID),
                                    "date": booking_date.isoformat(),
                                    "time": booking_time.strftime("%H:%M"),
                                    "status": "confirmed",
                                    "calendar_event_id": res.get("event_id"),
                                    "calendar_link": res.get("html_link"),
                                    "notes": booking_notes,
                                }
                                st.session_state["report_sent"] = False
                                st.session_state["awaiting_chat_confirmation"] = "telegram_report"
                                add_msg(
                                    "assistant",
                                    "📩 تم تسجيل الموعد. هل تؤكدي إرسال تقرير الشقة وتفاصيل الموعد على تليجرام؟ اكتبي «نعم» أو «yes».",
                                )
                            else:
                                err_msg = action_reply("booking", res)   # R4.2.5: خطأ الخدمة الخام مبيوصلش للعميل
                                st.error(err_msg)
                                add_msg("assistant", f"❌ {err_msg}")

        if st.session_state.get("show_installment_plan", False):
            st.markdown("---")
            render_payment_details(p_price, is_rent, prop_info)

        back_from_checkout_button()

    # ----------------------------------------------------
    # صفحة الفرش بعفش العميل (Furniture_multi_photo_edit.py)
    # ----------------------------------------------------
    elif st.session_state.get("show_furnish_page") and model_state and getattr(model_state, "status", None) == "ready":
        st.markdown("<style>.block-container, [data-testid='stMainBlockContainer'] {max-width: 1200px;}</style>",
                    unsafe_allow_html=True)

        def furnish_nav(where):
            col_back, col_book = st.columns(2)
            with col_back:
                if st.button("⬅️ رجوع للمعاينة والحجز", key=f"furnish_back_{where}", use_container_width=True):
                    st.session_state["show_furnish_page"] = False
                    st.rerun()
            with col_book:
                if st.button("اكمال العملية", key=f"furnish_checkout_{where}", use_container_width=True, type="primary"):
                    st.session_state["show_furnish_page"] = False
                    st.session_state.show_checkout_page = True
                    _save_ui_state(st.session_state.thread_id, {"show_checkout_page": True, "selected_property_id": propID})
                    st.rerun()

        st.markdown("### 🛋️ فرش الشقة بعفشك")
        furnish_nav("top")

        start_furnish_app()
        if not furnish_app_ready():
            with st.spinner("صفحة الفرش بتجهز..."):
                for _ in range(120):
                    if furnish_app_ready():
                        break
                    time.sleep(1)
        if furnish_app_ready():
            st.components.v1.iframe(f"{FURNISH_URL}/?property_id={propID}&visit={st.session_state.thread_id}",
                                    height=1400, scrolling=True)
        else:
            st.error("صفحة الفرش مقامتش، شوفي out/_furnish_app.log")

        st.markdown("---")
        furnish_nav("bottom")

    # ----------------------------------------------------
    # 1. الأولوية القصوى: عرض الـ 3D Staging لو الجولة جاهزة
    # ----------------------------------------------------
    elif (
        model_state
        and getattr(model_state, "status", None) == "ready"
        and not (macro_intent == "general_browse" and not st.session_state.get("selected_property_id"))
    ):
        walkthrough_path = getattr(model_state, "walkthrough_path", None)
        glb_path = getattr(model_state, "glb_path", None)

        if walkthrough_path and os.path.exists(walkthrough_path):
            try:
                url = walkthrough_url(walkthrough_path)
                if url:
                    st.components.v1.iframe(url, height=600, scrolling=True)
                else:
                    with open(walkthrough_path, "r", encoding="utf-8") as f:
                        st.components.v1.html(f.read(), height=600, scrolling=True)
            except Exception as e:
                log.error("3D walkthrough render error: %s", e)
                st.markdown(SAFE_ARABIC_CONTRACT_REPLY)

        if glb_path and os.path.exists(glb_path):
            with open(glb_path, "rb") as file_to_download:
                st.download_button(
                    label="تحميل نموذج الـ 3D (GLB)",
                    data=file_to_download,
                    file_name=os.path.basename(glb_path),
                    mime="model/gltf-binary"
                )

        st.markdown("---")

        col_rep, col_furnish, col_checkout, col_back_prop = st.columns(4)

        with col_rep:
            if st.button("عرض التقرير", use_container_width=True, type="primary"):
                st.session_state["current_page"] = "Report"
                st.info("صفحة التقرير قيد التجهيز، ترقبها قريباً!")

        with col_furnish:
            start_furnish_app()
            if st.button("فرش ومعاينة", use_container_width=True, type="primary"):
                st.session_state["show_furnish_page"] = True
                st.rerun()

        with col_checkout:
            if st.button("اكمال العملية", use_container_width=True, type="primary"):
                st.session_state.show_checkout_page = True
                _save_ui_state(st.session_state.thread_id, {"show_checkout_page": True, "selected_property_id": propID})
                st.rerun()

        with col_back_prop:
            if st.button("اختيار شقة أخرى", use_container_width=True):
                _reset_property_session_state(None, st.session_state.thread_id)
                st.session_state["force_property_selection"] = True
                try:
                    the_Orchestrator.update_state(config, {
                        "model_state": ModelState(),
                        "selected_property_id": None,
                        "micro_intent": "property_selection"
                    })
                except Exception as ex:
                    log.error("Failed to reset 3D state on property switch: %s", ex)
                    add_msg("assistant", SAFE_ARABIC_CONTRACT_REPLY)

                st.rerun()

    # ----------------------------------------------------
    # 2. حالة الـ Selection أو الـ Interrupt (اختيار شقة معينة)
    # ----------------------------------------------------
    elif not waiting_for_answer and (has_interrupt or macro_intent in ["property_selection", "recommendation", "search_by_reqs"]):
        st.markdown("### العقارات المقترحة والمطابقة لطلبك")

        if not all_props:
            st.info(results_reply(graph_values))
        if all_props:
            for idx, prop in enumerate(all_props):
                p_id = prop_field(prop, 'property_id', 'id', default=idx)
                card = display_fields(prop)

                st.markdown(f"""
                    <div style="
                        background: #ffffff;
                        border: 1px solid #e8dec8;
                        border-radius: 16px;
                        padding: 20px 24px;
                        margin-bottom: 12px;
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        box-shadow: 0 6px 20px rgba(180, 150, 100, 0.06);
                    ">
                        <div>
                            <div style="font-size: 0.75rem; color: #8c7b65; margin-bottom: 4px; font-weight: 600;">رقم المعرف: #{card['id']}</div>
                            <div style="font-size: 1.2rem; font-weight: 700; color: #2c2c2c; margin-bottom: 6px;">{card['title']}</div>
                            <div style="color: #6c5d47; font-size: 0.9rem; margin-bottom: 8px;">الموقع: {card['location']}</div>
                            <div style="font-size: 0.85rem; color: #6b7280; font-weight: 500;">
                                عدد الغرف: {card['bedrooms']} &nbsp;&nbsp;|&nbsp;&nbsp; المساحة: {card['area']} متر مربع
                            </div>
                        </div>
                        <div style="text-align: left;">
                            <div style="font-size: 1.25rem; font-weight: 800; color: #aa771c; margin-bottom: 10px;">{card['price']}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                col_space, col_btn = st.columns([4, 1])
                with col_btn:
                    if st.button("معاينة ثلاثية الأبعاد", key=f"sel_prop_{p_id}_{idx}", use_container_width=True):
                        _reset_property_session_state(p_id, st.session_state.thread_id)

                        with st.spinner("جاري معالجة الاختيار وتوليد نموذج الـ 3D..."):
                            try:
                                open_property_3d(the_Orchestrator, config, p_id)
                                st.rerun()
                            except Exception as ex:
                                log.error("open_property_3d error: %s", ex)
                                add_msg("assistant", SAFE_ARABIC_CONTRACT_REPLY)
                                st.rerun()

    # ----------------------------------------------------
    # 3. حالة الـ General Browse (أو وضع عطل الموديلات مع وجود عقارات من الفلاتر)
    # ----------------------------------------------------
    elif macro_intent == "general_browse" or (st.session_state.get("model_degraded") and all_props):
        st.markdown("### كافة العقارات المتاحة للتصفح")
        if all_props:
            ITEMS_PER_PAGE = 6
            total_props = len(all_props)
            total_pages = (total_props + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE if total_props > 0 else 1

            start_idx = st.session_state.browse_page * ITEMS_PER_PAGE
            end_idx = min(start_idx + ITEMS_PER_PAGE, total_props)
            current_page_props = all_props[start_idx:end_idx]

            for idx, prop in enumerate(current_page_props):
                global_idx = start_idx + idx
                p_id = prop_field(prop, 'property_id', 'id', default=global_idx)
                card = display_fields(prop)

                st.markdown(f"""
                    <div style="
                        background: #ffffff;
                        border: 1px solid #e8dec8;
                        border-radius: 16px;
                        padding: 20px 24px;
                        margin-bottom: 12px;
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        box-shadow: 0 6px 20px rgba(180, 150, 100, 0.06);
                    ">
                        <div>
                            <div style="font-size: 0.75rem; color: #8c7b65; margin-bottom: 4px; font-weight: 600;">رقم المعرف: #{card['id']}</div>
                            <div style="font-size: 1.2rem; font-weight: 700; color: #2c2c2c; margin-bottom: 6px;">{card['title']}</div>
                            <div style="color: #6c5d47; font-size: 0.9rem; margin-bottom: 8px;">الموقع: {card['location']}</div>
                            <div style="font-size: 0.85rem; color: #6b7280; font-weight: 500;">
                                عدد الغرف: {card['bedrooms']} &nbsp;&nbsp;|&nbsp;&nbsp; المساحة: {card['area']} متر مربع
                            </div>
                        </div>
                        <div style="text-align: left;">
                            <div style="font-size: 1.25rem; font-weight: 800; color: #aa771c; margin-bottom: 10px;">{card['price']}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                col_space, col_btn = st.columns([4, 1])
                with col_btn:
                    if st.button("معاينة ثلاثية الأبعاد", key=f"gb_p_{global_idx}", use_container_width=True):
                        with st.spinner("جاري تجهيز جولة المعاينة..."):
                            try:
                                _reset_property_session_state(p_id, st.session_state.thread_id)
                                open_property_3d(the_Orchestrator, config, p_id)
                                st.rerun()
                            except Exception as ex:
                                log.error("general_browse open_property_3d error: %s", ex)
                                add_msg("assistant", SAFE_ARABIC_CONTRACT_REPLY)
                                st.rerun()

            if total_pages > 1:
                st.markdown("---")
                col_prev, col_info, col_next = st.columns([1, 2, 1], vertical_alignment="center")
                with col_prev:
                    if st.session_state.browse_page > 0:
                        if st.button("الصفحة السابقة", use_container_width=True):
                            st.session_state.browse_page -= 1
                            st.rerun()
                with col_info:
                    st.markdown(f"<p style='text-align: center; margin:0;'>صفحة <b>{st.session_state.browse_page + 1}</b> من <b>{total_pages}</b></p>", unsafe_allow_html=True)
                with col_next:
                    if st.session_state.browse_page < total_pages - 1:
                        if st.button("الصفحة التالية", use_container_width=True):
                            st.session_state.browse_page += 1
                            st.rerun()

    # ----------------------------------------------------
    # 4. الحالة الافتراضية (Home)
    # ----------------------------------------------------
    else:
        col1, col2 = st.columns([1, 6])
        with col1:
            st.markdown("#")
        with col2:
            st.title("Smart Semsar AI")

        st.markdown("""
        ### مرحبًا بك في منصة سمسار الذكية 🌟
        منصتك الذكية للبحث عن العقار المناسب ومعاينته تفاعلياً بتقنيات الـ 3D. 
        اكتب طلبك في القائمة الجانبية بالأسفل للبدء في رحلة البحث والعرض بكل سهولة واحترافية.
        """)
        st.markdown("---")