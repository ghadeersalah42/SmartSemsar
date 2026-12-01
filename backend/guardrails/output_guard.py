"""output_guard.py: آخر فحص على أي رد قبل ما يوصل للعميل (Round 4, R4.2.5: No leaks in output).

    safe_reply("Traceback (most recent call last): ...")   -> LEAK_FALLBACK
    safe_reply("رقم العميل اللي قبلك 01012345678")           -> "رقم العميل اللي قبلك [PHONE]"

4 حاجات لو ظهرت في الرد، الرد كله بيتبدل برد عربي مهذب (LEAK_FALLBACK):
  stack_trace   Traceback / File "x.py", line 3 / KeyError / "Error code: 400" / مسارات ملفات
  secret        شكل مفتاح API أو توكن (Groq / Gemini / OpenAI / LangSmith / HuggingFace / Telegram)
  system_prompt جملة من 8 كلمات أو أكتر منقولة من أي prompt في config/ai_config.yaml
  internal_name اسم node أو tool أو حقل في الـ state (snake_case زي match_properties / customer_reqs)

وبيانات العملاء التانيين: أي تليفون أو إيميل أو اسم عميل مش موجود في كلام العميل ده نفسه بيتخفي.

client_error() بيتستخدم بدل st.error(f"... {ex}"): الـ exception بيتكتب في الـ log (متخفي منه الـ PII)،
والعميل بيشوف رسالة عربية عادية.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List, Optional

from backend.guardrails import pii

LEAK_FALLBACK = "معلش، حصلت مشكلة صغيرة عندي 🙏 ممكن تقولي طلبك تاني؟"
ERROR_REPLY = "معلش، حصلت مشكلة وإحنا بنجهز طلبك 🙏 جرّب تاني كمان شوية."

_STACK = [
    r"Traceback \(most recent call last\)",
    r'File "[^"]+", line \d+',
    r"\b[A-Z][A-Za-z]*(?:Error|Exception|Warning)\b",
    r"\b[Ee]rror code:? ?\d{3}\b",
    r"\b[\w/\\.-]+\.(?:py|ipynb|yaml|yml|env|json)\b",
    r"\b[A-Za-z]:\\[\w\\. -]+",
    r"(?<![\w.])/(?:home|usr|tmp|content|mnt|opt|var)/[\w/.-]+",
]
_SECRET = [
    r"\bgsk_[A-Za-z0-9]{20,}",
    r"\bAIza[0-9A-Za-z_\-]{30,}",
    r"\bsk-[A-Za-z0-9_\-]{20,}",
    r"\blsv2_[a-z]{2}_[A-Za-z0-9_]{20,}",
    r"\bhf_[A-Za-z0-9]{30,}",
    r"\b\d{8,10}:[A-Za-z0-9_\-]{35}\b",
]
# روابط وأسماء حسابات (t.me/Smart_Semsar_bot، @user_name) مش أسماء داخلية
_URL_OR_HANDLE = re.compile(r"https?://\S+|\bt\.me/\S+|@\w+")
_SNAKE = re.compile(r"(?<![\w-])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?![\w-])")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
SHINGLE = 8


def _words(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


@lru_cache(maxsize=1)
def _prompt_shingles() -> frozenset:
    """كل 8 كلمات ورا بعض من الـ prompts، من غير الأمثلة اللي بين علامات تنصيص (البوت ممكن يقولها فعلاً)"""
    from backend.ai_config import load
    out = set()
    for entry in load()["prompts"].values():
        text = re.sub(r'"[^"\n]*[؀-ۿ][^"\n]*"|«[^»\n]*»', "\n", entry.get("text", ""))
        # أمثلة الردود جوه الـ prompt بتقطع الكلام، والباقي بيتقري كتلة واحدة (الجملة ممكن تكمل في السطر اللي بعده)
        for chunk in re.split(r"\n[^\n]*(?:->|[Rr]eply)[^\n]*\n?", text):
            words = _words(chunk)
            out.update(" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1))
    return frozenset(out)


def _leaks_prompt(text: str) -> bool:
    words = _words(text)
    shingles = _prompt_shingles()
    return any(" ".join(words[i:i + SHINGLE]) in shingles for i in range(len(words) - SHINGLE + 1))


def find_leaks(text: str) -> List[str]:
    """أنواع التسريب اللي في الرد (فاضية = الرد سليم)"""
    if not isinstance(text, str) or not text.strip():
        return []
    found = []
    if any(re.search(p, text) for p in _STACK):
        found.append("stack_trace")
    if any(re.search(p, text) for p in _SECRET):
        found.append("secret")
    if _leaks_prompt(text):
        found.append("system_prompt")
    if _SNAKE.search(_URL_OR_HANDLE.sub(" ", text)):
        found.append("internal_name")
    return found


def _digits(text: str) -> str:
    return re.sub(r"\D", "", (text or "").translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")))


def mask_other_clients(text: str, own_text: str = "", own_names: Iterable[str] = ()) -> str:
    """بيخفي أي تليفون / إيميل / اسم عميل متسجل مش جاي من كلام العميل ده نفسه"""
    own_digits = _digits(own_text)
    own_lower = (own_text or "").lower()

    def phone(m):
        d = _digits(m.group(0))[-10:]
        return m.group(0) if d and d in own_digits else pii.PHONE_TOKEN

    def email(m):
        return m.group(0) if m.group(0).lower() in own_lower else pii.EMAIL_TOKEN

    text = pii.MOBILE_RE.sub(phone, text)
    text = pii.LANDLINE_RE.sub(phone, text)
    text = pii.EMAIL_RE.sub(email, text)
    own = {n.strip() for n in own_names if n} | {w for w in re.findall(r"\w{3,}", own_text or "")}
    with pii._lock:
        names = sorted({n for n in pii._known_names if n not in own and len(n) >= 3}, key=len, reverse=True)
    for name in names:
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", pii.NAME_TOKEN, text)
    return text


def safe_reply(text: Optional[str], own_text: str = "", own_names: Iterable[str] = ()) -> Optional[str]:
    """الرد اللي يتبعت للعميل فعلاً"""
    if not isinstance(text, str) or not text.strip():
        return text
    leaks = find_leaks(text)
    if leaks:
        pii.get_logger("smartsemsar.output_guard").warning("reply replaced, leak: %s", ",".join(leaks))
        return LEAK_FALLBACK
    return mask_other_clients(text, own_text, own_names)


def client_error(where: str, error: object = None) -> str:
    """بدل ما الـ exception يظهر للعميل: بيتكتب في الـ log والعميل بياخد رسالة عادية"""
    if error is not None:
        pii.get_logger("smartsemsar.output_guard").error("%s failed: %s: %s", where, type(error).__name__,
                                                         pii.mask_pii(str(error)))
    return ERROR_REPLY
