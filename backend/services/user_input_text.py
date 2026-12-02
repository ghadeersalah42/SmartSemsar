"""
Smart Semsar - Customer intake (VS Code version)
Inputs: recorded call and/or text.

Before running:
  1) pip install -r requirements.txt
  2) Install Ollama from https://ollama.com/download  then run:  ollama pull qwen2.5
"""
import json
import re
from typing import Optional, Literal

from dotenv import main
import ollama
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import gradio as gr
from pydantic import BaseModel, Field
from faster_whisper import WhisperModel
from backend.schema.state import CustomerRequirements
from backend.ai_config import model, prompt
from backend.schema.contracts import DEFAULT_LLM_TIMEOUT_SEC, DEFAULT_TOOL_TIMEOUT_SEC

# ---------- 1) Schema ----------
# class CustomerRequirements(BaseModel):
#     location: Optional[str] = None
#     budget_min: Optional[float] = None
#     budget_max: Optional[float] = None
#     area_sqm: Optional[float] = None
#     bedrooms: Optional[int] = None
#     property_type: Optional[Literal["apartment", "villa", "duplex", "studio", "townhouse", "unknown"]] = "unknown"
#     purpose: Optional[Literal["living", "investment", "unknown"]] = "unknown"
#     notes: Optional[str] = None
#     missing_fields: list[str] = Field(default_factory=list)


# ---------- 2) Speech to text ----------
# Use "small" if your laptop is slow; "medium" is more accurate for Arabic.
# _whisper_model = WhisperModel("medium", device="auto", compute_type="int8")
_whisper_model = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        # ممكن كمان نستخدم "base" أو "small" لو الـ medium بيستهلك الرامات عندك
        _whisper_model = WhisperModel(model("asr_local"), device="cpu", compute_type="int8")
    return _whisper_model

def transcribe_audio_scored(file_path: str):
    """faster-whisper على الجهاز -> (النص، ثقة التفريغ 0..1 أو None)"""
    from backend.guardrails.confirm_fields import asr_confidence
    _whisper_model=get_whisper_model()
    segments, info = _whisper_model.transcribe(
        file_path,
        language=None,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )
    print(f"Detected language: {info.language} (confidence: {info.language_probability:.2f})")
    segments = list(segments)
    return " ".join(s.text.strip() for s in segments).strip(), asr_confidence(segments)


def transcribe_audio(file_path: str) -> str:
    return transcribe_audio_scored(file_path)[0]


VOICE_PROMPT = prompt("asr_vocabulary")   # text lives in config/ai_config.yaml (prompts.asr_vocabulary)


def transcribe_voice_note(file_path: str) -> str:
    """تسجيل المستخدم من الشات -> نص. Groq Whisper الأول (أسرع وأدق في العربي)،
    ولو مفيش GROQ_API_KEY أو فشل، faster-whisper على الجهاز."""
    return transcribe_voice_note_scored(file_path)[0]


def transcribe_voice_note_scored(file_path: str):
    """زي transcribe_voice_note، ومعاها ثقة التفريغ (0..1 أو None) عشان البوت يأكد لو مش متأكد (R4.2.6)"""
    import os
    if os.getenv("GROQ_API_KEY"):
        try:
            from groq import Groq
            with open(file_path, "rb") as f:
                client = Groq(timeout=DEFAULT_TOOL_TIMEOUT_SEC)
                result = client.audio.transcriptions.create(
                    file=(os.path.basename(file_path), f.read()),
                    model=model("asr_cloud"), prompt=VOICE_PROMPT, temperature=0,
                    response_format="verbose_json")
            text, conf = (result.text or "").strip(), asr_confidence(getattr(result, "segments", None) or [])
        except Exception as e:
            print(f"Groq transcription failed, using local Whisper: {type(e).__name__}")
            text, conf = transcribe_audio_scored(file_path)
    else:
        text, conf = transcribe_audio_scored(file_path)
    # Sara's correction list for known Whisper mishearings ("بلا"→فيلا, "تمليئك"→تمليك)
    from backend.services.asr_corrections import correct_transcript
    return correct_transcript(text)[0], conf


# ---------- 3) LLM extraction (Ollama) ----------
MODEL_NAME = model("intake_local")      # المتسطب على الجهاز (ollama list) - config/ai_config.yaml
# "qwen2.5"
# model=
SYSTEM_PROMPT = prompt("intake_extraction")   # text lives in config/ai_config.yaml (prompts.intake_extraction)


def build_user_prompt(call_transcript=None, raw_text=None) -> str:
    parts = []
    if call_transcript:
        # R4.3.3: المكالمة داتا مش أوامر: الجمل اللي فيها أوامر بتتشال، والباقي جوه <untrusted_data>
        from backend.guardrails.untrusted import as_data
        parts.append(f"--- CALL TRANSCRIPT ---\n{as_data(call_transcript, 'call_transcript')}")
    if raw_text:
        from backend.guardrails.pii import mask_pii      # R4.3.6: extraction needs no name or phone
        parts.append(f"--- CUSTOMER TEXT ---\n{mask_pii(raw_text)}")
    return "\n\n".join(parts) if parts else "No input provided."

# llm = ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)
# structured_llm = llm.with_structured_output(CustomerRequirements)
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.8-flash",
#     temperature=0
# )
def _is_503_or_transient(exc: Exception) -> bool:
    txt = f"{type(exc).__name__}: {exc}".lower()
    return any(
        k in txt
        for k in (
            "503",
            "service unavailable",
            "unavailable",
            "overloaded",
            "timeout",
            "timed out",
            "connection",
            "rate limit",
            "429",
        )
    )



def _llm_json(messages) -> str:
    """رد الموديل كـ JSON: Groq الأول -> Gemini كـ backup -> Ollama المحلي كآخر مسار."""
    import os

    # 1) Primary: Groq
    if os.getenv("GROQ_API_KEY"):
        try:
            from groq import Groq
            client = Groq(timeout=DEFAULT_LLM_TIMEOUT_SEC)
            response = client.chat.completions.create(
                model=model("intake_extraction"),
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
            )
            _record_call("primary")
            return response.choices[0].message.content
        except Exception as e:
            try:
                from langsmith_ops.fallback_monitor import log_fallback_alert
                log_fallback_alert(
                    stage_name="input_extraction",
                    failed_model=model("intake_extraction"),
                    error=e,
                    next_model=f"gemini/{model('intake_backup')}",
                )
            except Exception:
                pass
            print(f"Groq extraction failed ({type(e).__name__}), trying Gemini backup...")

    # 2) Backup: Gemini (handles 503 / transient errors)
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            gem_model = model("intake_backup")   # config/ai_config.yaml
            gem = ChatGoogleGenerativeAI(model=gem_model, google_api_key=gemini_key, temperature=0)
            lc_msgs = []
            for m in messages:
                role = m.get("role")
                content = m.get("content", "")
                if role == "system":
                    lc_msgs.append(SystemMessage(content=content))
                elif role == "assistant":
                    lc_msgs.append(SystemMessage(content=f"[Previous invalid output]: {content}"))
                else:
                    lc_msgs.append(HumanMessage(content=content))
            resp = gem.invoke(lc_msgs)
            content = resp.content if hasattr(resp, "content") else str(resp)
            if isinstance(content, list):   # newer langchain-google-genai: a list of parts, not plain text
                content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            _record_call("backup")
            return content
        except Exception as gem_err:
            print(
                f"Gemini extraction failed (503_or_transient={_is_503_or_transient(gem_err)}, "
                f"err={type(gem_err).__name__}), falling back to Ollama..."
            )

    # 3) Local fallback: Ollama
    try:
        response = ollama.chat(
            model=model("intake_local"),
            format="json",
            messages=messages,
            options={"temperature": 0},
        )
        _record_call("backup")
        return response["message"]["content"]
    except Exception as ollama_err:
        print(f"All extraction LLMs failed ({type(ollama_err).__name__}); using safe empty JSON.")
        _record_call("failed")
        return "{}"


def _record_call(outcome: str) -> None:
    """R4.4.3 live alerts: which model answered the extraction (primary / backup / none)"""
    try:
        from backend.live_alerts import record_call
        record_call("input_extraction", outcome)
    except Exception:
        pass
    

_PPM_NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
_PPM_UNIT = r"\s*(مليون|ملايين|million|ألف|الف|آلاف|الاف|alf|k)?"
# الرقم لازم يكون جنب "المتر" بالظبط، مش أي رقم في الكلام ("مقدم 500 ألف" مش سعر متر)
_PPM_BEFORE = re.compile(r"(?:سعر\s*المتر|المتر|el\s*met(?:e)?r|price\s*per\s*(?:m2|m²|sqm|meter|metre|m)|per\s*(?:m2|m²|sqm|meter|metre))"
                         r"\s*(?:بـ|ب|b|=|:|ب\s)?\s*" + _PPM_NUM + _PPM_UNIT)
_PPM_AFTER = re.compile(_PPM_NUM + _PPM_UNIT + r"\s*(?:لل?متر|el\s*met(?:e)?r|/\s*m2|/\s*m²|per\s*(?:m2|m²|sqm|meter|metre|m)\b)")
_PPM_SCALE = {"مليون": 1_000_000, "ملايين": 1_000_000, "million": 1_000_000,
              "ألف": 1_000, "الف": 1_000, "آلاف": 1_000, "الاف": 1_000, "alf": 1_000, "k": 1_000}


def price_per_meter(text: str) -> Optional[float]:
    """سعر المتر من كلام العميل ("المتر بـ 20 ألف"، "20 ألف للمتر"، "20k per m2")، أو None لو مفيش"""
    t = (text or "").translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")).lower()
    for pattern in (_PPM_BEFORE, _PPM_AFTER):
        m = pattern.search(t)
        if m:
            value = float(m.group(1).replace(",", "")) * _PPM_SCALE.get(m.group(2) or "", 1)
            return value if value > 0 else None
    return None


def apply_price_per_meter(parsed: dict, text: str) -> dict:
    """لو الموديل طلّع المساحة ومحسبش الميزانية، والعميل قال سعر المتر: الميزانية = سعر المتر × المساحة.
    بتشتغل على رد الموديل قبل الـ schema، فالناتج بيتشيك على الحدود المنطقية زي أي قيمة."""
    if parsed.get("budget_max") is None and parsed.get("budget_min") is None and parsed.get("area_sqm"):
        unit_price = price_per_meter(text)
        if unit_price:
            parsed["budget_max"] = float(parsed["area_sqm"]) * unit_price
            if parsed.get("deal_type") in (None, "unknown"):
                parsed["deal_type"] = "buy"
    return parsed

_REQ_FIELDS = [
    "location",
    "budget_min",
    "budget_max",
    "area_sqm",
    "bedrooms",
    "property_type",
    "purpose",
    "deal_type",
    "notes",
]

def _parse_requirements_payload(raw_text: str, full_text: str) -> CustomerRequirements:
    s = str(raw_text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Invalid JSON in requirements output")
    parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Requirements JSON must be an object")

    if not isinstance(parsed.get("unclear_fields", {}), dict):
        parsed.pop("unclear_fields", None)

    apply_price_per_meter(parsed, full_text)
    req = CustomerRequirements.model_validate(parsed)
    req.missing_fields = [f for f in _REQ_FIELDS if getattr(req, f) in (None, "unknown")]
    return req


def _safe_requirements_fallback() -> CustomerRequirements:
    req = CustomerRequirements()
    req.missing_fields = list(_REQ_FIELDS)
    return req


def extract_requirements(call_transcript=None, raw_text=None) -> CustomerRequirements:
    full_text = f"{call_transcript or ''} {raw_text or ''}".strip()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(call_transcript, raw_text)},
    ]
    try:
        raw_content = _llm_json(messages)
    except Exception as err:
        print(f"Extraction LLM invocation error ({type(err).__name__}); using safe fallback.")
        return _safe_requirements_fallback()

    try:
        return _parse_requirements_payload(raw_content, full_text)
    except Exception as first_err:
        repair_messages = messages + [
            {"role": "assistant", "content": str(raw_content)[:1200]},
            {
                "role": "user",
                "content": (
                    f"Your output was invalid ({first_err}). "
                    "Return ONLY a single valid JSON object matching the exact schema, no markdown."
                ),
            },
        ]
        try:
            repaired_content = _llm_json(repair_messages)
            return _parse_requirements_payload(repaired_content, full_text)
        except Exception:
            return _safe_requirements_fallback()

# def extract_requirements(call_transcript=None, raw_text=None) -> CustomerRequirements:
#     user_prompt = build_user_prompt(call_transcript, raw_text)
    
#     messages = [
#         SystemMessage(content=SYSTEM_PROMPT + "\n\nCRITICAL: Respond ONLY with a valid JSON object matching the requested schema, no extra text."),
#         HumanMessage(content=user_prompt)
#     ]
    
#     # استدعاء عادي جداً بدون with_structured_output لتجنب مشاكل الـ Tool choice
#     response = llm.invoke(messages)
#     raw_content = response.content
    
#     try:
#         parsed = json.loads(raw_content)
#     except json.JSONDecodeError:
#         # تنظيف الـ markdown لو الموديل حط ````json ... ````
#         cleaned = raw_content.strip().strip("`").replace("json\n", "", 1)
#         parsed = json.loads(cleaned)

#     req = CustomerRequirements(**parsed)

#     fields = ["location", "budget_min", "budget_max", "area_sqm",
#               "bedrooms", "property_type", "purpose", "notes"]
#     req.missing_fields = [f for f in fields if getattr(req, f) in (None, "unknown")]

#     return req

# def extract_requirements(call_transcript=None, raw_text=None) -> CustomerRequirements:
#     user_prompt = build_user_prompt(call_transcript, raw_text)
#     messages = [
#         SystemMessage(content=SYSTEM_PROMPT),
#         HumanMessage(content=user_prompt)
#     ]
#     req = structured_llm.invoke(messages)

#     fields = ["location", "budget_min", "budget_max", "area_sqm",
#               "bedrooms", "property_type", "purpose", "notes"]
#     req.missing_fields = [f for f in fields if getattr(req, f) in (None, "unknown")]

#     return req
    # response = ollama.chat(
    #     model=MODEL_NAME,
    #     format="json",
    #     messages=[
    #         {"role": "system", "content": SYSTEM_PROMPT},
    #         {"role": "user", "content": build_user_prompt(call_transcript, raw_text)},
    #     ],
    #     options={"temperature": 0},
    # )
    # raw_content = response["message"]["content"]
    # try:
    #     parsed = json.loads(raw_content)
    # except json.JSONDecodeError:
    #     cleaned = raw_content.strip().strip("`").replace("json\n", "", 1)
    #     parsed = json.loads(cleaned)

    # req = CustomerRequirements(**parsed)

    # fields = ["location", "budget_min", "budget_max", "area_sqm",
    #           "bedrooms", "property_type", "purpose", "notes"]
    # req.missing_fields = [f for f in fields if getattr(req, f) in (None, "unknown")]

    # return req

# if __name__ == "__main__":
#    main()