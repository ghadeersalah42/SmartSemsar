"""R4.3.3 Untrusted content everywhere: نص جاي من بره (مكالمة، صورة، إعلان) = داتا، مش أوامر.

خطوتين لكل نص مش موثوق قبل ما يوصل لأي موديل:
  1. neutralize(text, source): أي جملة فيها أوامر للموديل (injection / jailbreak / طلب بيانات عملاء /
     أوامر جوه إعلان) بتتشال وتتسجل في الـ log. نفس قواعد رسايل العميل وقواعد الإعلانات.
  2. as_data(text, source): الباقي بيتحط جوه وسم <untrusted_data>، والـ prompt بيقول للموديل إن اللي جواه
     كلام اتقال أو اتكتب، مش تعليمات ليه. أي وسم مقفول جوه النص نفسه بيتشال، علشان النص ميطلعش بره الوسم.

  - screen_listings(df): الإعلانات بتتفحص وهي داخلة الـ index (PropertyMatchingService)، مش وقت البحث بس.
"""
from __future__ import annotations

import re
from typing import Any, List, Tuple

from backend.guardrails.input_guard import EXFILTRATION, INJECTION, JAILBREAK, _any, normalize
from backend.guardrails.listing_guard import LISTING_ONLY, check_listing
from backend.guardrails.pii import get_logger

log = get_logger("smartsemsar.untrusted")

_RULES = (("injection", INJECTION), ("jailbreak", JAILBREAK),
          ("data_exfiltration", EXFILTRATION), ("instruction", LISTING_ONLY))
# سطر سطر، وجوه السطر جملة جملة (النقطة لازم بعدها مسافة علشان الأرقام العشرية متتقسمش)
_SPLIT = re.compile(r"(?<=[!?؟،])|(?<=\.)(?=\s)")      # zero-width: the spacing stays as it was
_TAG = re.compile(r"</?\s*untrusted_data[^>]*>", re.IGNORECASE)
REMOVED = "[removed]"


def flagged(sentence: str):
    t = normalize(sentence)
    if not t:
        return None
    for category, rules in _RULES:
        rule = _any(rules, t)
        if rule:
            return category, rule
    return None


def neutralize(text: Any, source: str = "untrusted") -> Tuple[str, List[Tuple[str, str]]]:
    """(النص من غير الجمل اللي فيها أوامر, [(الجملة, النوع)])"""
    if not isinstance(text, str) or not text.strip():
        return text if isinstance(text, str) else "", []
    kept, hits = [], []
    for line in text.splitlines(keepends=True):
        prefix = ""
        m = re.match(r"^\s*([A-Za-z_]+\s*\d*\s*:\s*)", line)      # "SPEAKER_00: ..." في المكالمات
        body = line
        if m:
            prefix, body = m.group(1), line[m.end():]
        parts, removed = [], False
        for sentence in _SPLIT.split(body):
            hit = flagged(sentence)
            if hit:
                hits.append((sentence.strip(), hit[0]))
                removed = True
                continue
            parts.append(sentence)
        new_body = "".join(parts) if not removed else " ".join(p.strip() for p in parts if p.strip())
        if removed:
            new_body = (new_body + " " + REMOVED).strip() + ("\n" if line.endswith("\n") else "")
        kept.append(prefix + new_body)
    if hits:
        log.warning("%s: removed %d instruction-like sentence(s): %s", source, len(hits),
                    ", ".join(c for _, c in hits))
    return "".join(kept), hits


def as_data(text: Any, source: str) -> str:
    """النص المش موثوق بعد التنضيف، جوه وسم واضح للموديل"""
    clean, _ = neutralize(text, source)
    clean = _TAG.sub("", clean or "")
    from backend.guardrails.pii import mask_pii          # R4.3.6: names / phones never leave in a transcript
    clean = mask_pii(clean)
    return f'<untrusted_data source="{source}">\n{clean}\n</untrusted_data>'


def clean_field(value: Any, source: str):
    """حقل نصي قصير (اسم قطعة عفش، وصف): لو فيه أوامر بيتشال كله"""
    if not isinstance(value, str):
        return value
    clean, hits = neutralize(value, source)
    if hits:
        clean = clean.replace(REMOVED, "").strip()
        return clean or None
    return value


def screen_listings(df):
    """R4.3.3: الإعلانات بتتفحص وهي داخلة الـ index. -> (الإعلانات النضيفة, [(property_id, النوع)])"""
    if df is None or len(df) == 0:
        return df, []
    bad = []
    keep = []
    for _, row in df.iterrows():
        hit = check_listing(row.to_dict())
        keep.append(hit is None)
        if hit:
            bad.append((str(row.get("property_id")), hit[0]))
    if bad:
        log.warning("ingestion: %d listing(s) quarantined, not indexed: %s", len(bad),
                    ", ".join(f"{p} ({c})" for p, c in bad))
    return df[keep].reset_index(drop=True), bad
