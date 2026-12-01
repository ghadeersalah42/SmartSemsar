"""routing_node.py: LangGraph node that decides what happens after the 3D
model step. There is no "classic" / 2D fallback path here - once the GLB
model is ready, the only next stop is furniture placement.

Reads from state:
    model_state : ModelState

Writes to state:
    next_step : "3d_staging" | "retry" | "error" | "furniture"
    error     : str | None
"""

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from backend.schema.state import AgentState, PropertyItem
from typing import List, Optional
from dotenv import load_dotenv, find_dotenv
from pathlib import Path
from backend.guardrails.actions import strip_unconfirmed_claims
from backend.guardrails.grounding import ground_free_text
from backend.agents.structured_llm import structured_llm
from backend.guardrails.pii import safe_print
from backend.ai_config import model, prompt

PROJECT_ROOT = Path(__file__).resolve().parents[2]      # SmartSemsar/ (فيه .env)، مش backend/agents
load_dotenv(PROJECT_ROOT / ".env")

EDIT_MARKERS = (
    "خلي", "غير", "عدل", "قلل", "زود", "بدل", "بلاش", "مش عايز",
    "الميزانية بقت", "ارخص", "أرخص", "اغلى", "أغلى", "اكبر", "أكبر",
    "اصغر", "أصغر", "khali", "ghayar", "zawed", "ar5as",
)


def _has_edit_phrasing(text: str) -> bool:
    t = (text or "").strip().lower()
    return any(m in t for m in EDIT_MARKERS)


class MacroIntentClassifier(BaseModel):
    macro_intent: str = Field(
        description=(
            "Must be strictly one of: "
            "'search_by_reqs', "
            "'sketch_based_search', "
            "'direct_sketch_staging', "
            "'general_browse', "
            "'request_sketch_upload'"
        )
    )
    reasoning: str = Field(description="سبب اختيار هذه النية باختصار")
    suggested_reply: str = Field(
        description="رد ترحيبي/توجيهي بالعامية المصرية يناسب نية العميل"
    )
    quick_actions: List[str] = Field(
        default_factory=lambda: [
            "🔍 بحث بمواصفات محددة",
            "📐 بحث عن شقة شبه السكيتش",
            "🛋️ فرش وتحويل السكيتش لـ 3D",
            "🏢 تصفح كل الشقق المتاحة"
        ],
        description="الخيارات الأربعة الرئيسية للـ UI"
    )

_structured_orchestrator = None


def get_structured_orchestrator():
    """الموديل بيتعمل أول ما يتطلب مش وقت الـ import، فالملف بيتحمل حتى لو GROQ_API_KEY مش موجود (التستات مثلاً)"""
    global _structured_orchestrator
    if _structured_orchestrator is None:
        _structured_orchestrator = structured_llm(MacroIntentClassifier, model("orchestrator"))   # فيه fallback لو الـ tool call رجع فاضي
    return _structured_orchestrator

ORCHESTRATOR_PROMPT = prompt("orchestrator")   # text lives in config/ai_config.yaml (prompts.orchestrator)

DEFAULT_QUICK_ACTIONS = [
    "🔍 بحث بمواصفات محددة",
    "📐 بحث عن شقة شبه السكيتش",
    "🛋️ فرش وتحويل السكيتش لـ 3D",
    "🏢 تصفح كل الشقق المتاحة"
]

def supervisor_router_node(state: AgentState) -> dict:
    print("\n🧠 [Supervisor Router] Evaluating macro entry point...")
    user_query = state.get("user_query") or ""
    current_state = state.get("current_stage") or ""
    macro_intent = state.get("macro_intent") or ""
    has_sketch = bool(state.get("uploaded_sketch_path"))

    if current_state == "property_results_displayed":
        if macro_intent == "general_browse" and has_sketch:
            return {
                "macro_intent": "direct_sketch_staging",
                "micro_intent": "",
            }
        return {
            "macro_intent": "search_by_reqs",
            "micro_intent": "",
        }

    if not user_query:
        print("📌 Initial load: Fetching default properties catalog.")
        return {
            "macro_intent": "general_browse"
        }

    formatted_prompt = ORCHESTRATOR_PROMPT.format(
        query=user_query,
        has_sketch=has_sketch
    )

    result = get_structured_orchestrator().invoke(formatted_prompt)

    valid_macro = {
        "search_by_reqs",
        "sketch_based_search",
        "direct_sketch_staging",
        "general_browse",
        "request_sketch_upload",
    }
    is_fallback = result.macro_intent not in valid_macro
    macro = result.macro_intent if not is_fallback else "general_browse"
    raw_reply = getattr(result, "suggested_reply", None)
    if is_fallback:
        reply = (
            "⚠️ نواجه حالياً مشكلة مؤقتة في نماذج الذكاء الاصطناعي، "
            "وتم التحويل تلقائياً إلى التصفح والبحث بالخصائص المتاحة مع إيقاف أي إجراءات مؤقتاً."
        )
    else:
        reply = raw_reply.strip() if isinstance(raw_reply, str) and raw_reply.strip() else "أهلاً بك! كيف يمكنني مساعدتك اليوم؟"

    # الموديل ميقدرش يحجز ولا يبعت: أي رد بيدعي كده بيتشال (No false claims of actions)
    reply = strip_unconfirmed_claims(reply)
    # Grounded replies: الموديل مبيشوفش الداتابيز، فميكتبش سعر ولا مساحة ولا أوض العميل مقالهاش
    # R4.2.4: الجملة اللي فيها كمبوند أو تاريخ العميل مقالهوش بتتشال كمان
    reply = ground_free_text(reply, user_query)

    print(f"🎯 Detected Path: {macro}")
    safe_print(f"💡 Reason: {result.reasoning or 'Fallback / no reason provided'}")

    updates = {
        "macro_intent": macro,
        "agent_response": reply,
        "quick_actions": DEFAULT_QUICK_ACTIONS,
    }
    # لو الكلام فيه صيغة تعديل، نسيب micro_intent فاضي عشان detect_micro_intent يطلّع modify_search
    if macro == "search_by_reqs" and not _has_edit_phrasing(user_query):
        updates["micro_intent"] = "new_search"
    return updates


def routing_node(state: AgentState) -> dict:
    model_state = state.get("model_state")

    if model_state is None or model_state.status == "pending":
        return {"next_step": "3d_staging"}

    if model_state.status == "building":
        return {"next_step": "retry"}

    if model_state.status == "failed":
        return {"next_step": "error", "error_message": model_state.error or "3D model build failed."}

    # status == "ready" -> hand off to furniture placement
    return {"next_step": "furniture"}