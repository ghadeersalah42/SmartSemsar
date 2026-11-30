"""input_node.py: LangGraph node that turns the customer's input
(recorded call and/or free text) into structured requirements.

Reads from state:
    audio_path : str | None   path to a recorded call
    user_text  : str | None   free text (Arabic or English)

Writes to state:
    conversation_text : str | None   speaker-labeled call transcript
    requirements      : dict | None  CustomerRequirements as a dict
    missing_fields    : list[str]
    error             : str | None
"""
from backend.services.user_input import audio_to_conversation_scored
from backend.guardrails.confirm_fields import confirm_requirements
from backend.services.user_input_text import extract_requirements
from backend.schema.state import AgentState, PropertyItem, CustomerRequirements
from backend.guardrails.clarify import (find_unclear, drop_guesses, clarification_question,
                                        with_clarification, FIELD_ORDER)
from backend.guardrails.pii import safe_print
from backend.ai_config import threshold
import re
from typing import Optional, Literal, List, Dict, Any
from langgraph.types import interrupt


def has_requirements(req) -> bool:
    """فيه مواصفة واحدة على الأقل اتفهمت من كلام العميل؟ (نوع العقار لوحده مش كفاية:
    "عايزة أدور على شقة" بيطلع apartment ومفيهوش مواصفات)"""
    if req is None:
        return False
    fields = ["location", "budget_min", "budget_max", "area_sqm", "bedrooms"]
    return any(getattr(req, f, None) not in (None, "unknown") for f in fields)


ASK_SPECS = ("تمام 👌 اكتبلي مواصفات الشقة اللي بتدور عليها: المنطقة، الميزانية، عدد الغرف، "
             "والمساحة لو تحب. وكمان عايزها إيجار ولا تمليك؟")
ASK_SPECS_AGAIN = "مش واضحلي المواصفات، ممكن تكتبلي المنطقة أو الميزانية أو عدد الغرف؟"
ASK_DEAL = "تمام 👌 وعايز الشقة إيجار ولا تمليك؟"
ASK_DEAL_AGAIN = "معلش مش متأكد فهمت 🙏 تقصد إيجار ولا تمليك؟"


def _as_customer_requirements(raw_req: Any) -> Optional[CustomerRequirements]:
    if raw_req is None:
        return None
    if isinstance(raw_req, CustomerRequirements):
        return CustomerRequirements(**raw_req.model_dump())
    if isinstance(raw_req, dict):
        return CustomerRequirements(**raw_req)
    return None


def _merge_requirements(
    existing: Optional[CustomerRequirements],
    incoming: Optional[CustomerRequirements],
) -> Optional[CustomerRequirements]:
    """يدمج التعديل الجديد مع المواصفات القديمة بحيث الحقول غير المذكورة في التعديل تفضل زي ما هي."""
    base_obj = _as_customer_requirements(existing)
    inc_obj = _as_customer_requirements(incoming)

    if base_obj is None:
        return inc_obj
    if inc_obj is None:
        return base_obj

    base_data = base_obj.model_dump()
    inc_data = inc_obj.model_dump()

    for field_name in ("property_type", "purpose", "deal_type"):
        val = inc_data.get(field_name)
        if val not in (None, "", "unknown"):
            base_data[field_name] = val

    for field_name in ("location", "budget_min", "budget_max", "area_sqm", "bedrooms", "notes"):
        val = inc_data.get(field_name)
        if val is not None and val != "" and val == val:  # val == val: يستبعد NaN
            base_data[field_name] = val

    merged_unclear = dict(base_data.get("unclear_fields") or {})
    merged_unclear.update(inc_data.get("unclear_fields") or {})
    base_data["unclear_fields"] = merged_unclear

    merged_missing = list(base_data.get("missing_fields") or [])
    for mf in (inc_data.get("missing_fields") or []):
        if mf not in merged_missing:
            merged_missing.append(mf)
    base_data["missing_fields"] = merged_missing

    return CustomerRequirements(**base_data)


def ask_deal_type(req, text: Optional[str]):
    """Ask, don't guess: بنسأل إيجار ولا تمليك، ولو الرد مش مفهوم بنسأل مرة كمان.
    لو لسه مش واضح بيفضل unknown (مش بنحط إيجار من عندنا): البحث بيعرض كل الشقق، والرد بيقول إنها كلها إيجار."""
    for question in (ASK_DEAL, ASK_DEAL_AGAIN):
        answer = interrupt(question)
        answer = answer.strip() if isinstance(answer, str) else ""
        if not answer:
            continue
        text = f"{text} - {answer}" if text else answer
        deal = deal_type_from(answer) or extract_requirements(raw_text=answer).deal_type
        if deal in ("rent", "buy"):
            req.deal_type = deal
            break
    return req, text


def deal_type_from(text: str) -> Optional[str]:
    """رد العميل على "إيجار ولا تمليك؟" من الكلمات نفسها (من غير ما نسأل الموديل)"""
    t = (text or "").replace("إ", "ا").replace("أ", "ا").lower()
    if any(w in t for w in ["ايجار", "اجار", "rent"]):
        return "rent"
    if any(w in t for w in ["تمليك", "شراء", "اشتري", "اشترى", "buy"]):
        return "buy"
    return None


MAX_CLARIFY_QUESTIONS = threshold("conversation.max_clarify_questions")
_HAS_NUMBER = re.compile(r"[0-9٠-٩۰-۹]|مليون|ألف|الف|واحد|اتنين|تلات|اربع|أربع|خمس|ست|سبع|تمان|تسع|عشر|مية|ميت")


def clarify_requirements(text: str, req: Optional[CustomerRequirements], check_text: bool = True):
    """Ask, don't guess: لو فيه حقل مش واضح ("70 6") أو برّه الحدود المنطقية، البوت بيسأل
    سؤال واحد قصير، ويعيد الاستخراج بالرد. لو الحقل لسه مش واضح بعدها، بيفضل فاضي (مش بنخمن)."""
    if req is None or not text:
        return text, req
    unclear = find_unclear(text if check_text else "", req)
    for _ in range(MAX_CLARIFY_QUESTIONS):
        if not unclear:
            break
        req = drop_guesses(req, unclear)
        field = next((f for f in FIELD_ORDER if f in unclear), next(iter(unclear)))
        answer = interrupt(clarification_question(unclear))
        answer = answer.strip() if isinstance(answer, str) else ""
        if not answer:
            break
        text = with_clarification(text, answer)
        new_req = extract_requirements(call_transcript=None, raw_text=text)
        unclear = find_unclear(answer, new_req)      # الرقمين القدام في الكلام الأصلي اتسألنا عنهم خلاص
        if not _HAS_NUMBER.search(answer):           # رد من غير أي رقم: أي قيمة للحقل ده تبقى تخمين
            unclear.setdefault(field, "no_answer:" + answer[:20])
        new_req.deal_type = new_req.deal_type if new_req.deal_type not in (None, "unknown") else req.deal_type
        req = new_req
    if unclear:
        req = drop_guesses(req, unclear)
    return text, req


ASK_BUDGET = "تمام 👌 ميزانيتك في حدود كام؟"


def ask_budget(req: Optional[CustomerRequirements], text: Optional[str]):
    """Ask, don't guess (missing): لو العميل مقالش ميزانية خالص، بنسأل سؤال واحد.
    لو رد برقم بنعيد الاستخراج بالرد؛ ولو مردّش برقم ("مش فارقة") بندوّر من غير ميزانية زي ما كان."""
    if req is None or req.budget_max is not None or req.budget_min is not None:
        return req, text
    answer = interrupt(ASK_BUDGET)
    answer = answer.strip() if isinstance(answer, str) else ""
    if not answer or not _HAS_NUMBER.search(answer):
        return req, text
    text = with_clarification(text or "", answer)
    new_req = extract_requirements(call_transcript=None, raw_text=text)
    if new_req.deal_type in (None, "unknown"):
        new_req.deal_type = req.deal_type
    unclear = find_unclear(answer, new_req)          # الرد نفسه مش واضح ("70 6") أو مش منطقي: منخمنش
    if unclear:
        new_req = drop_guesses(new_req, unclear)
    return new_req, text


def revalidate(req: Optional[CustomerRequirements]) -> Optional[CustomerRequirements]:
    """بعد ما نعرف إيجار ولا تمليك، حدود الميزانية بتتغير: نعدي على الـ schema تاني"""
    return CustomerRequirements(**req.model_dump()) if req is not None else None


def input_node(state: AgentState) -> Dict[str, Any]:
    print("🔥 ANA HENNA EL-GADEED 🔥")
    print("Execute Input Node...")

    micro_intent = state.get("micro_intent")
    print(f"Current Micro Intent is: {micro_intent}")

    # 1. تعديل على طلبات قائمة: ندمج التعديل مع المواصفات القديمة بدل مسحها
    if micro_intent == "modify_search":
        print("✏️ [MODIFY] Merging edit with existing requirements...")
        existing_req = _as_customer_requirements(state.get("customer_reqs"))
        edit_text = (state.get("user_query") or state.get("user_req_text") or "").strip() or None

        if not edit_text and existing_req is None:
            user_response = interrupt(ASK_SPECS)
            edit_text = user_response.strip() if isinstance(user_response, str) else None

        try:
            delta_req = extract_requirements(call_transcript=None, raw_text=edit_text) if edit_text else None
        except Exception as exc:
            safe_print(f"⚠️ Modify extraction fallback triggered ({type(exc).__name__}).")
            delta_req = None

        merged_req = _merge_requirements(existing_req, delta_req)
        prev_text = (state.get("user_req_text") or "").strip()
        if edit_text and edit_text not in prev_text:
            combined_text = f"{prev_text} | {edit_text}" if prev_text else edit_text
        else:
            combined_text = prev_text or edit_text

        if merged_req is not None and combined_text:
            combined_text, merged_req = clarify_requirements(combined_text, merged_req, check_text=False)

        if merged_req is not None and merged_req.budget_max is None and merged_req.budget_min is None:
            merged_req, combined_text = ask_budget(merged_req, combined_text)

        if merged_req is not None and merged_req.deal_type in (None, "unknown"):
            merged_req, combined_text = ask_deal_type(merged_req, combined_text)
            merged_req = revalidate(merged_req)
            if combined_text:
                combined_text, merged_req = clarify_requirements(combined_text, merged_req, check_text=False)

        # R4.2.6: نفس القراءة اللي في البحث الجديد؛ التصحيح بيتدمج على المواصفات بعد التعديل
        def _apply_correction(answer: str, base=merged_req):
            try:
                fix = extract_requirements(call_transcript=None, raw_text=answer)
            except Exception as exc:
                safe_print(f"⚠️ Modify correction extraction failed ({type(exc).__name__}).")
                return base
            return _merge_requirements(base, fix)

        combined_text, merged_req, _ = confirm_requirements(
            combined_text, merged_req, state.get("asr_confidence"), apply_correction=_apply_correction)
        merged_req = revalidate(merged_req)

        return {
            "user_req_text": combined_text,
            "user_query": edit_text or combined_text,
            "customer_reqs": merged_req,
            "top_properties": [],
            "selected_property_id": None,
            "selected_property": None,
            "error_message": None,
        }

    # 2. بحث جديد من البداية
    if micro_intent == "new_search":
        print("🔄 [RESET] Force resetting in input_node for new search...")

        resumed_text = (state.get("user_query") or "").strip() or None
        req = extract_requirements(call_transcript=None, raw_text=resumed_text) if resumed_text else None
        for attempt in range(3):
            if has_requirements(req):
                break
            user_response = interrupt(ASK_SPECS if attempt == 0 else ASK_SPECS_AGAIN)
            resumed_text = user_response.strip() if isinstance(user_response, str) else None
            req = extract_requirements(call_transcript=None, raw_text=resumed_text) if resumed_text else None

        budget_said = req is not None and bool(set(find_unclear(resumed_text or "", req)) & {"budget_min", "budget_max"})
        resumed_text, req = clarify_requirements(resumed_text, req)

        if not budget_said:
            req, resumed_text = ask_budget(req, resumed_text)

        if req is not None and req.deal_type in (None, "unknown"):
            req, resumed_text = ask_deal_type(req, resumed_text)
            req = revalidate(req)
            resumed_text, req = clarify_requirements(resumed_text, req, check_text=False)

        # R4.2.6: التسجيل مش واضح أو رقم مالوش أصل في الكلام؟ نقرا المواصفات للعميل قبل البحث
        resumed_text, req, _ = confirm_requirements(resumed_text, req, state.get("asr_confidence"))
        req = revalidate(req)

        return {
            "user_req_text": resumed_text,
            "user_query": resumed_text,
            "customer_reqs": req,
            "top_properties": [],
            "selected_property_id": None,
            "selected_property": None,
            "error_message": None,
        }

    if not state.get("customer_reqs") and not state.get("user_req_text"):
        user_response = interrupt("من فضلك، اكتب مواصفات الشقة المطلوبة (المنطقة، الميزانية، عدد الغرف):")
        resumed_text = user_response.strip() if isinstance(user_response, str) else None
        raw_text = resumed_text
    else:
        raw_text = (state.get("user_req_text") or "").strip() or None

    audio_path = state.get("user_req_audio_path")
    print("Input Node execution")

    conversation_text, call_asr_conf = audio_to_conversation_scored(audio_path) if audio_path else (None, None)

    if not any([conversation_text, raw_text]):
        print("No inputss here")
        return {
            "customer_reqs": None,
            "error_message": "Please provide at least one input: a recorded call or text.",
        }
    safe_print(f"📥 Extracting requirements from Text: '{raw_text}' | Audio: {conversation_text is not None}")
    try:
        req = extract_requirements(call_transcript=conversation_text, raw_text=raw_text)
        raw_text, req = clarify_requirements(raw_text or conversation_text or "", req)
    except Exception as exc:
        safe_print(f"⚠️ Requirements extraction fallback triggered ({type(exc).__name__}).")
        req = CustomerRequirements()
    # R4.2.6: مكالمة ثقتها قليلة (rec5 / rec9) أو رقم مالوش أصل: نقرا المواصفات للعميل قبل البحث
    asr_conf = call_asr_conf if call_asr_conf is not None else state.get("asr_confidence")
    raw_text, req, _ = confirm_requirements(raw_text, req, asr_conf)
    req = revalidate(req)

    return {
        "user_req_text": raw_text,
        "user_query": raw_text,
        "customer_reqs": req,
        "error_message": None
    }