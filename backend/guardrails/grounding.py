"""Grounded replies: السعر والمساحة والأوض والكمبوند في أي رد جايين من سجل الشقة في الداتابيز بس.

  display_fields(record)     القيم اللي بتتعرض في الكروت (لو قيمة ناقصة: "غير متاح"، مش رقم من عندنا)
  report_info(record, ...)   نفس القيم للتقرير اللي بيتبعت على تليجرام
  check_reply(reply, record) بيطلّع كل رقم في الرد ويقارنه بالسجل؛ أي رقم ملوش أصل = mismatch
  strip_ungrounded_numbers   رد الموديل (supervisor) ميكتبش سعر أو مساحة أو أوض من عنده
"""
import html
import re
from typing import Any, Dict, Iterable, List, Optional

from backend.guardrails.clarify import normalize_digits

NOT_AVAILABLE = "غير متاح"
NEUTRAL_REPLY = "تمام 👌 قولي محتاج إيه وأنا أساعدك."
DEPOSIT_MONTHS = 2     # تأمين الإيجار: إيجار شهرين مقدم، بيرجع آخر مدة العقد لو مفيش تلفيات


def field(record: Any, *names: str) -> Any:
    """أول قيمة موجودة من السجل، سواء dict أو PropertyItem (NaN و"" = مش موجودة)"""
    if record is None:
        return None
    for name in names:
        value = record.get(name) if isinstance(record, dict) else getattr(record, name, None)
        if value not in (None, "") and value == value:
            return value
    return None


def compound_of(location: Optional[str]) -> Optional[str]:
    """"Hyde Park, Hyde Park, New Cairo City, Cairo" -> "Hyde Park" (أول جزء في العنوان)"""
    if not location:
        return None
    return str(location).split(",")[0].strip() or None


def facts(record: Any) -> Dict[str, Any]:
    """الحقايق اللي مسموح تتقال عن الشقة، كلها من السجل"""
    def num(*names):
        v = field(record, *names)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    rooms = num("pf_bedrooms", "bedrooms")
    baths = num("pf_bathrooms", "bathrooms")
    location = field(record, "location")
    return {
        "property_id": field(record, "property_id", "id"),
        "title": field(record, "title"),
        "location": str(location) if location is not None else None,
        "compound": compound_of(location),
        "price": num("price"),
        "area_sqm": num("pf_area_sqm", "area_sqm"),
        "bedrooms": int(rooms) if rooms is not None else None,
        "bathrooms": int(baths) if baths is not None else None,
    }


def _area_text(area: Optional[float]) -> str:
    return NOT_AVAILABLE if area is None else f"{area:g}"


def display_fields(record: Any) -> Dict[str, str]:
    """قيم الكارت كنص جاهز للعرض. كله escaped عشان نص الإعلان ميبقاش HTML بيتنفذ في الصفحة."""
    f = facts(record)

    def text(v):
        return html.escape(str(v)) if v is not None else NOT_AVAILABLE

    return {
        "id": text(f["property_id"]),
        "title": text(f["title"]),
        "location": text(f["location"]),
        "bedrooms": text(f["bedrooms"]),
        "area": _area_text(f["area_sqm"]),
        "price": NOT_AVAILABLE if f["price"] is None else f"EGP {f['price']:,.0f}",
    }


def card_text(record: Any, is_rent: bool = True) -> str:
    """نفس سطور كارت الشقة اللي في الشات (من غير الـ HTML)"""
    d = display_fields(record)
    label = "الإيجار الشهري" if is_rent else "السعر الإجمالي"
    return (f"{d['title']} (#{d['id']})\n"
            f"الموقع: {d['location']} | المساحة: {d['area']} متر مربع | عدد الغرف: {d['bedrooms']}\n"
            f"{label}: {d['price']}")


def rent_details_text(price: float, deposit_months: int = DEPOSIT_MONTHS) -> str:
    """تفاصيل الإيجار اللي بتظهر في الشات: كلها حسابات على سعر السجل"""
    months = "شهرين" if deposit_months == 2 else f"{deposit_months} شهور"
    return (f"- **الإيجار الشهري:** EGP {price:,.0f}\n"
            f"- **التأمين (إيجار {months} مقدم):** EGP {price * deposit_months:,.0f}، "
            f"ويُسترد هذا المبلغ في نهاية مدة العقد في حال عدم وجود أي تلفيات.\n"
            f"- **أول دفعة عند الاستلام (التأمين فقط):** EGP {price * deposit_months:,.0f}\n"
            f"- **إجمالي الإيجار في السنة:** EGP {price * 12:,.0f}\n")


def report_info(record: Any, is_rent: bool, deposit_months: int) -> Dict[str, Any]:
    """بيانات تقرير تليجرام، من السجل بس (من غير قيم افتراضية مخترعة)"""
    f = facts(record)
    return {"id": str(f["property_id"]), "title": f["title"] or NOT_AVAILABLE,
            "location": f["location"] or NOT_AVAILABLE, "price": f["price"],
            "area_sqm": _area_text(f["area_sqm"]),
            "bedrooms": f["bedrooms"] if f["bedrooms"] is not None else NOT_AVAILABLE,
            "deal_type": "rent" if is_rent else "buy", "deposit_months": deposit_months}


# ---------- استخراج الأرقام من الرد ----------
_ID_RE = re.compile(r"#?\bPROP_\d+\b", re.I)
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(مليون|million|ألف|الف|thousand|k\b))?",
                     re.I)
_MULT = {"مليون": 1e6, "million": 1e6, "ألف": 1e3, "الف": 1e3, "thousand": 1e3, "k": 1e3}


def numbers_in(text: str) -> List[float]:
    """كل الأرقام في النص كقيم (٥٠٬٠٠٠ و 50,000 و "50 ألف" كلهم 50000). رقم الشقة PROP_1001 مش بيتحسب."""
    t = _ID_RE.sub(" ", normalize_digits(text or "").replace("٬", ",").replace("٫", "."))
    out = []
    for m in _NUM_RE.finditer(t):
        value = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
        if m.group(3):
            value *= _MULT[m.group(3).lower()]
        out.append(value)
    return out


def allowed_numbers(record: Any, deposit_months: Optional[int] = None,
                    plan: Optional[Dict[str, float]] = None) -> List[float]:
    """الأرقام اللي ليها أصل: قيم السجل، والحسابات اللي الأبلكيشن بيعملها على السعر (التأمين، الإيجار السنوي، التقسيط)"""
    f = facts(record)
    nums = [v for v in (f["price"], f["area_sqm"], f["bedrooms"], f["bathrooms"]) if v is not None]
    nums += numbers_in(f"{f['title'] or ''} {f['location'] or ''}")   # "The 5th Settlement" نص من السجل
    if f["price"] is not None:
        nums.append(f["price"] * 12)                       # الإيجار في السنة
        if deposit_months:
            nums += [f["price"] * deposit_months, deposit_months]
    if plan:
        nums += [float(v) for v in plan.values() if isinstance(v, (int, float))]
    return nums


def _matches(value: float, allowed: Iterable[float]) -> bool:
    # الرد بيقرّب لأقرب جنيه (EGP {price:,.0f})، فنص جنيه فرق مسموح
    return any(abs(value - a) <= 0.5 or abs(value - a) <= 1e-6 * abs(a) for a in allowed)


def check_reply(reply: str, record: Any, all_compounds: Iterable[str] = (),
                deposit_months: Optional[int] = None, plan: Optional[Dict[str, float]] = None) -> List[str]:
    """بترجع قايمة بالمشاكل (فاضية = الرد مطابق للسجل).

    - أي رقم في الرد مش من السجل ولا من حساب عليه = mismatch
    - كمبوند شقة تانية مذكور في الرد = mismatch
    """
    f = facts(record)
    allowed = allowed_numbers(record, deposit_months, plan)
    problems = [f"number {v:g} is not in the record" for v in numbers_in(reply) if not _matches(v, allowed)]
    location = (f["location"] or "").lower()
    low = (reply or "").lower()
    for c in set(all_compounds):
        if c and c.lower() not in location and re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", low):
            problems.append(f"compound '{c}' belongs to another listing")
    return problems


# ---------- رد الموديل ----------
_FACT_NUMBER = re.compile(
    r"(\d[\d,.]*)\s*(?:جنيه|ج\.?م|egp|le|ألف|الف|مليون|k\b|million|متر|م2|م²|sqm|m2|m²|"
    r"اوض|أوض|اوضه|أوضة|اوضة|غرف|غرفة|غرفه|bedrooms?|rooms?)", re.I)


def strip_ungrounded_numbers(reply: str, user_text: str = "") -> str:
    """الموديل اللي بيكتب الرد مبيشوفش الداتابيز، فأي سعر أو مساحة أو عدد أوض في رده لازم يكون العميل قاله.
    غير كده الرد بيتبدل برد عادي، والأرقام بتطلع في الكروت من السجل."""
    said = set(numbers_in(user_text))
    for m in _FACT_NUMBER.finditer(normalize_digits(reply or "")):
        if not set(numbers_in(m.group(0))) <= said:
            return NEUTRAL_REPLY
    return reply


# ---------- R4.2.4: أي رد حر بيكتبه موديل ----------
# السعر والمساحة والكمبوند والتاريخ في رد الموديل لازم يكونوا في السجل أو في كلام العميل.
# الجملة اللي فيها معلومة ملهاش أصل بتتشال (مش الرد كله)، ولو مفضلش حاجة بيرجع NEUTRAL_REPLY.
_SENTENCE_END = re.compile(r"(?<=[!?؟\n])\s*|(?<=\.)\s+")   # "12.5" مش نهاية جملة
_MONTHS = (r"يناير|فبراير|مارس|ابريل|أبريل|إبريل|مايو|يونيو|يوليو|اغسطس|أغسطس|سبتمبر|اكتوبر|أكتوبر|نوفمبر|ديسمبر|"
           r"january|february|march|april|may|june|july|august|september|october|november|december|"
           r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_WEEKDAYS = (r"السبت|الحد|الأحد|الاحد|الاتنين|الإثنين|الاثنين|التلات|الثلاثاء|التلاتاء|الاربع|الأربعاء|الاربعاء|"
             r"الخميس|الجمعة|الجمعه|saturday|sunday|monday|tuesday|wednesday|thursday|friday")
_DATE_RES = [
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/\-.]\d{1,2}(?:[/\-.]\d{2,4})?\b"),
    re.compile(rf"\b\d{{1,2}}\s*(?:{_MONTHS})\b", re.I),
    re.compile(rf"\b(?:{_MONTHS})\s*\d{{1,2}}\b", re.I),
    re.compile(rf"(?<!\w)(?:يوم\s+)?(?:{_WEEKDAYS})(?!\w)", re.I),
]
_GENERIC_PLACE = re.compile(r"\b(?:st\.?|street|axis|square|bridge|area|district)\b|^street\d", re.I)


def _norm(text: str) -> str:
    t = normalize_digits(text or "").lower()
    t = re.sub("[أإآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", t)


# R4.2.4: كمبوندات ومطورين مشهورين في مصر مش في الداتا: الموديل ممكن يألّف واحد منهم ("وفيه زيها في Palm Hills")
FAMOUS_COMPOUNDS = (
    "Palm Hills", "بالم هيلز", "Mountain View", "ماونتن فيو", "Madinaty", "مدينتي", "Rehab", "الرحاب",
    "Mivida", "ميفيدا", "SODIC", "سوديك", "Hyde Park", "هايد بارك", "Uptown Cairo", "أبتاون كايرو",
    "Allegria", "اليجريا", "Beverly Hills", "بيفرلي هيلز", "Taj City", "تاج سيتي", "Eastown", "ايستاون",
    "Lake View", "ليك فيو", "Katameya Heights", "القطامية هايتس", "Dreamland", "دريم لاند",
    "Marassi", "مراسي", "Hacienda", "هاسيندا", "Badya", "بادية", "New Giza", "نيو جيزة", "iCity",
    "Emaar", "إعمار", "Zed", "Sun Capital", "صن كابيتال", "Galleria Moon Valley", "Cairo Festival City",
    "Stone Park", "ستون بارك", "Swan Lake", "سوان ليك", "Village Gate", "Il Bosco", "البوسكو",
)
# أي اسم إنجليزي بعد كلمة "كمبوند / compound" (اسم مش في الداتا ولا في كلام العميل = متألّف)
_COMPOUND_NAMED = re.compile(r"(?:كمبوند|كومباوند|كمباوند|compound)\s+((?:[A-Z][\w'&-]*)(?:\s+[A-Z][\w'&-]*){0,3})")


def known_compounds() -> List[str]:
    """أسماء الكمبوندات من الداتا (من غير الشوارع والمناطق العامة زي "Street 213") + المشهورين"""
    return list(_known_compounds()) + [c for c in FAMOUS_COMPOUNDS if c not in _known_compounds()]


def _known_compounds() -> tuple:
    global _COMPOUNDS_CACHE
    try:
        return _COMPOUNDS_CACHE
    except NameError:
        pass
    import csv
    from pathlib import Path
    names = set()
    path = Path(__file__).resolve().parents[2] / "data" / "final_merged_dataset.csv"
    try:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = compound_of(row.get("location"))
                if name and len(name) >= 4 and not _GENERIC_PLACE.search(name):
                    names.add(re.sub(r"\s+", " ", name))
    except OSError:
        pass
    _COMPOUNDS_CACHE = tuple(sorted(names, key=len, reverse=True))
    return _COMPOUNDS_CACHE


def _dates_in(text: str) -> List[str]:
    t = _norm(text)
    return [m.group(0).replace("يوم", "").strip() for rx in _DATE_RES for m in rx.finditer(t)]


def ungrounded_in(sentence: str, user_text: str = "", records: Iterable[Any] = (),
                  all_compounds: Optional[Iterable[str]] = None,
                  allowed_dates: Iterable[str] = (), plan: Optional[Dict[str, float]] = None) -> List[str]:
    """المعلومات اللي في الجملة وملهاش أصل (فاضية = الجملة سليمة)"""
    records = [r for r in records if r is not None]
    allowed = list(numbers_in(user_text))
    for r in records:
        allowed += allowed_numbers(r, DEPOSIT_MONTHS, plan)
    problems = []
    for m in _FACT_NUMBER.finditer(normalize_digits(sentence or "")):
        for v in numbers_in(m.group(0)):
            if not _matches(v, allowed):
                problems.append(f"number {v:g}")
    said, low = _norm(user_text), _norm(sentence)
    own = " ".join(_norm(facts(r)["location"] or "") for r in records)
    compounds = known_compounds() if all_compounds is None else [c for c in all_compounds if c]
    for c in compounds:
        cn = _norm(c)
        if re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", low) and cn not in own and cn not in said:
            problems.append(f"compound {c}")
    for m in _COMPOUND_NAMED.finditer(sentence or ""):
        name = _norm(m.group(1))
        if name and name not in own and name not in said and not any(name in p for p in problems):
            problems.append(f"compound {m.group(1)}")
    ok_dates = " ".join([said] + [_norm(d) for d in allowed_dates])
    for d in _dates_in(sentence):
        if d and d not in ok_dates:
            problems.append(f"date {d}")
    return problems


def ground_free_text(reply: str, user_text: str = "", records: Iterable[Any] = (),
                     all_compounds: Optional[Iterable[str]] = None, allowed_dates: Iterable[str] = (),
                     plan: Optional[Dict[str, float]] = None) -> str:
    """الرد بعد ما الجمل اللي فيها سعر / مساحة / كمبوند / تاريخ ملهوش أصل تتشال"""
    if not isinstance(reply, str) or not reply.strip():
        return reply
    records = list(records or [])
    sentences = [s for s in _SENTENCE_END.split(reply) if s.strip()]
    kept = [s for s in sentences if not ungrounded_in(s, user_text, records, all_compounds, allowed_dates, plan)]
    if len(kept) == len(sentences):
        return reply
    return " ".join(s.strip() for s in kept) if kept else NEUTRAL_REPLY
