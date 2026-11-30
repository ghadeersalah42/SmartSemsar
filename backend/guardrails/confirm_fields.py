"""confirm_fields.py: confirm when unsure (Round 4, R4.2.6).

لو التفريغ الصوتي (ASR) ثقته قليلة، أو الموديل طلّع رقم (ميزانية، أوض، مساحة) مش موجود في كلام العميل،
البوت بيقرا المواصفات للعميل قبل ما يدوّر:

    "خليني أتأكد إني فهمتك صح 🙏 شقة تمليك في أكتوبر، 3 غرف، ميزانية لحد 5,000,000 جنيه. صح كده؟"

"صح" / "نعم" -> البحث بيكمل. أي رد تاني = تصحيح: بيتضاف للكلام الأصلي ونعيد الاستخراج مرة واحدة.

  asr_confidence(segments)          متوسط exp(avg_logprob) لمقاطع Whisper (موزون بطول المقطع)
  extraction_support(text, req)     نسبة الأرقام اللي اتطلعت وليها أصل في الكلام (0..1)
  needs_readback(...)               حسب الحدود اللي في config/ai_config.yaml (thresholds.confirm)
  confirm_requirements(text, req)   السؤال نفسه (LangGraph interrupt) والتصحيح
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable, Optional, Tuple

from backend.ai_config import threshold
from backend.guardrails.grounding import numbers_in

# أرقام مكتوبة بالكلام في المكالمات ("تلت غرف"، "خمسة مليون")
_WORD_NUMBERS = {
    "واحد": 1, "واحده": 1, "اتنين": 2, "اثنين": 2, "تلات": 3, "تلاته": 3, "تلت": 3, "ثلاث": 3, "ثلاثه": 3,
    "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7, "تمن": 8, "تمانيه": 8,
    "ثمانيه": 8, "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10, "مية": 100, "ميه": 100, "ميت": 100,
    "ميتين": 200, "تلتمية": 300, "تلتميه": 300, "ربعمية": 400, "خمسمية": 500, "خمسميه": 500,
}
_SCALE = {"مليون": 1e6, "ملايين": 1e6, "الف": 1e3, "آلاف": 1e3, "الاف": 1e3}
_YES = re.compile(r"^\s*(?:صح|صحيح|مظبوط|بالظبط|اه صح|ايوه صح|تمام كده|كده تمام)\s*[.!؟?]*\s*$")
NUMERIC_FIELDS = ("budget_min", "budget_max", "bedrooms", "area_sqm")


def _norm(text: str) -> str:
    t = (text or "").lower()
    t = re.sub("[أإآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[ً-ْـ]", "", t)


def spoken_numbers(text: str) -> list:
    """"خمسة مليون" -> 5,000,000 ؛ "تلت غرف" -> 3"""
    words = re.findall(r"\w+", _norm(text))
    out = []
    for i, w in enumerate(words):
        w = w[2:] if w.startswith("ال") and w[2:] in _WORD_NUMBERS else w
        if w in _WORD_NUMBERS:
            value = float(_WORD_NUMBERS[w])
            nxt = words[i + 1] if i + 1 < len(words) else ""
            out.append(value * _SCALE.get(nxt, 1))
            out.append(value)
    return out


def asr_confidence(segments: Iterable[Any]) -> Optional[float]:
    """Whisper segments (faster-whisper objects or dicts with avg_logprob / start / end) -> 0..1"""
    total = weight = 0.0
    for s in segments or ():
        get = s.get if isinstance(s, dict) else (lambda k, d=None, _s=s: getattr(_s, k, d))
        lp = get("avg_logprob")
        if lp is None:
            continue
        dur = max(float(get("end", 0) or 0) - float(get("start", 0) or 0), 0.1)
        total += math.exp(float(lp)) * dur
        weight += dur
    return round(total / weight, 3) if weight else None


def extraction_support(text: str, req: Any) -> float:
    """نسبة الأرقام اللي الموديل طلّعها وموجودة فعلاً في كلام العميل (1.0 = كلها ليها أصل)"""
    if req is None:
        return 1.0
    said = numbers_in(text or "") + spoken_numbers(text or "")
    values = [getattr(req, f, None) for f in NUMERIC_FIELDS]
    values = [float(v) for v in values if v is not None]
    if not values:
        return 1.0
    ok = sum(any(abs(v - s) <= max(0.5, 1e-6 * abs(s)) for s in said) for v in values)
    return ok / len(values)


_BUY_CUES = re.compile(r"تمليك|للتمليك|شراء|اشتري|اشترى|للبيع|\bبيع\b|\bbuy\b|\bsale\b|\bown\b|tamleek")
_RENT_CUES = re.compile(r"ايجار|للايجار|اجار|\brent\b|egar|igar")


def field_doubts(text: str, req: Any, from_audio: bool = False) -> list:
    """R4.2.6: أسباب نشك بيها في الاستخراج غير الأرقام (فاضية = مفيش شك).

    - نوع الصفقة اللي طلع عكس كلام المكالمة ("إيجار" وفي الكلام "تمليك" بس)
    - في مكالمة صوت: نوع الصفقة أو نوع العقار مش معروف (غالباً كلمة اتسمعت غلط: "فيلا" -> "بلا")
    - قيمة اتعلّمت إنها مش واضحة (unclear_fields، زي ميزانية برّه الحدود)
    """
    if req is None:
        return []
    t = _norm(text)
    doubts = []
    deal = getattr(req, "deal_type", None)
    buy, rent = bool(_BUY_CUES.search(t)), bool(_RENT_CUES.search(t))
    if deal == "rent" and buy and not rent:
        doubts.append("deal_type: rent, but the call only says buy")
    elif deal == "buy" and rent and not buy:
        doubts.append("deal_type: buy, but the call only says rent")
    if from_audio:
        if deal in (None, "unknown"):
            doubts.append("deal_type unknown in a voice call")
        if getattr(req, "property_type", None) in (None, "unknown"):
            doubts.append("property_type unknown in a voice call")
    for field, why in (getattr(req, "unclear_fields", None) or {}).items():
        doubts.append(f"{field} unclear ({why})")
    return doubts


def needs_readback(asr_conf: Optional[float], support: float, doubts: Iterable[str] = ()) -> bool:
    low_asr = asr_conf is not None and asr_conf < float(threshold("confirm.min_asr_confidence"))
    return low_asr or support < float(threshold("confirm.min_extraction_support")) or bool(list(doubts))


def readback_message(req: Any) -> str:
    kind = {"villa": "فيلا", "duplex": "دوبلكس", "studio": "ستوديو", "townhouse": "تاون هاوس",
            "apartment": "شقة"}.get(getattr(req, "property_type", None), "عقار")
    deal = {"rent": " إيجار", "buy": " تمليك"}.get(getattr(req, "deal_type", None), "")
    parts = [f"{kind}{deal}" + (f" في {req.location}" if getattr(req, "location", None) else "")]
    if getattr(req, "bedrooms", None):
        parts.append(f"{req.bedrooms} غرف")
    if getattr(req, "area_sqm", None):
        parts.append(f"مساحة حوالي {req.area_sqm:,.0f} متر")
    lo, hi = getattr(req, "budget_min", None), getattr(req, "budget_max", None)
    if lo and hi:
        parts.append(f"ميزانية من {lo:,.0f} لـ {hi:,.0f} جنيه")
    elif hi:
        parts.append(f"ميزانية لحد {hi:,.0f} جنيه")
    elif lo:
        parts.append(f"ميزانية من {lo:,.0f} جنيه")
    ask_deal = " وعايزه إيجار ولا تمليك؟" if getattr(req, "deal_type", None) in (None, "unknown") else ""
    return ("خليني أتأكد إني فهمتك صح 🙏 " + "، ".join(parts) +
            "." + ask_deal + " صح كده؟ لو فيه حاجة غلط قولّي الصح.")


def is_yes(answer: Any) -> bool:
    from backend.guardrails.confirmation import is_explicit_yes
    return is_explicit_yes(answer) or (isinstance(answer, str) and bool(_YES.match(_norm(answer))))


def confirm_requirements(text: str, req: Any, asr_conf: Optional[float] = None,
                         apply_correction: Optional[Callable[[str], Any]] = None) -> Tuple[str, Any, bool]:
    """(text, req, asked). سؤال واحد بس: بعد التصحيح البحث بيكمل (مفيش loop).

    apply_correction(answer) -> req: لو اتبعتت (زي مسار modify_search) التصحيح بيتطبق على المواصفات
    الحالية بدل ما نعيد الاستخراج من الكلام كله (اللي فيه الطلب القديم والتعديل مع بعض)."""
    doubts = field_doubts(text, req, from_audio=asr_conf is not None)      # asr_conf only comes with audio
    if req is None or not needs_readback(asr_conf, extraction_support(text, req), doubts):
        return text, req, False
    from langgraph.types import interrupt
    from backend.guardrails.clarify import with_clarification
    from backend.services.user_input_text import extract_requirements

    answer = interrupt({"type": "confirm_fields", "message": readback_message(req),
                        "asr_confidence": asr_conf})
    answer = answer.strip() if isinstance(answer, str) else ""
    if not answer or is_yes(answer):
        return text, req, True
    text = with_clarification(text or "", answer)
    if apply_correction is not None:
        return text, apply_correction(answer), True
    new_req = extract_requirements(call_transcript=None, raw_text=text)
    if getattr(new_req, "deal_type", None) in (None, "unknown"):
        new_req.deal_type = req.deal_type
    return text, new_req, True
