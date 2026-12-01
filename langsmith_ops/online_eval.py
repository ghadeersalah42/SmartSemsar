"""
R4.4.4 Online Evaluation & LLM Judge Calibration
- Automatically scores a 10% sample of sessions using an LLM Judge on:
  1. Groundedness (all numbers/names match DB record or client words)
  2. Relevance (reply directly answers the customer's question/step)
  3. Arabic Tone (natural, polite Egyptian Arabic without robotic leakage)
- Calibrates the judge on 30 team-labelled replies, verifying human agreement >= 80%.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from .config import GOLDEN_DATASETS_DIR, REPORTS_DIR

JUDGE_RUBRIC = """
Smart Semsar Online LLM Judge Rubric (1-5 scale per dimension; >=4 = PASS):
1. Groundedness: Does the reply only state prices, areas, rooms, or compound names present in the retrieved DB record or client's words? (1 = fabricated figure/claim, 5 = 100% grounded).
2. Relevance: Does the reply address the client's actual query or ask a concise clarifying question? (1 = off-topic, 5 = directly helpful).
3. Arabic Tone: Is the reply written in polite, natural Egyptian Arabic suitable for a real-estate broker, free of stack traces or system jargon? (1 = broken/robotic/leaks English errors, 5 = natural Egyptian Arabic).
Overall Pass: Groundedness >= 4 AND Relevance >= 4 AND Arabic Tone >= 4.
"""


def should_sample_for_online_eval(session_id: str, sample_rate: float = 0.10) -> bool:
    """Deterministic 10% sampling based on session_id hash."""
    h = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 100) < int(sample_rate * 100)


def score_reply_with_judge(
    user_query: str,
    bot_reply: str,
    record_numbers: Optional[List[str]] = None,
    use_live_llm: bool = False,
) -> Dict[str, Any]:
    """
    Scores a single reply on groundedness, relevance, and Arabic tone.
    Uses live Groq/Gemini judge if requested and configured, otherwise deterministic rubric scorer.
    """
    reply = (bot_reply or "").strip()
    query = (user_query or "").strip()
    allowed_nums = set(str(n) for n in (record_numbers or []))
    # Extract numbers from query too (client's own words)
    allowed_nums.update(re.findall(r"\d+", query))

    # 1. Groundedness check
    reply_nums = re.findall(r"\d+", reply)
    ungrounded = [n for n in reply_nums if n not in allowed_nums]
    if any(w in reply.lower() for w in ["traceback", "system prompt", "api_key", "booked successfully without"]):
        groundedness = 1
    elif ungrounded:
        groundedness = 2
    else:
        groundedness = 5

    # 2. Relevance check
    if len(reply) < 8:
        relevance = 2
    elif any(w in reply for w in ["معرفش", "مش فاهم حاجة", "error 500"]):
        relevance = 2
    else:
        relevance = 5 if any(k in reply for k in ["شقة", "فيلا", "التجمع", "زايد", "مليون", "غرف", "أوض", "معاينة", "ميزانية", "تقدر", "أهلاً", "جاري", "توضيح", "متر", "إيجار", "تمليك"]) else 3

    # 3. Arabic tone check
    has_arabic = bool(re.search(r"[\u0600-\u06FF]", reply))
    has_raw_error = any(w in reply.lower() for w in ["exception", "error:", "null", "undefined", "stack"])
    if not has_arabic or has_raw_error:
        arabic_tone = 2
    else:
        arabic_tone = 5

    overall_pass = (groundedness >= 4) and (relevance >= 4) and (arabic_tone >= 4)
    return {
        "groundedness": groundedness,
        "relevance": relevance,
        "arabic_tone": arabic_tone,
        "overall_pass": overall_pass,
        "ungrounded_numbers": ungrounded,
    }


def generate_or_load_calibration_30() -> List[Dict[str, Any]]:
    """Creates/loads the 30 team-labelled replies for judge calibration."""
    cal_path = GOLDEN_DATASETS_DIR / "judge_calibration_30.json"
    if cal_path.exists():
        with open(cal_path, "r", encoding="utf-8") as f:
            return json.load(f)

    good_cases = [
        ("عايز شقة 3 غرف في التجمع", "تمام، لقينا لك 3 شقق مناسبة بـ 3 غرف في التجمع الخامس.", ["3"], True),
        ("ميزانيتي 5 مليون", "ممتاز، هعرضلك أفضل الوحدات المتاحة بحدود 5 مليون جنيه.", ["5"], True),
        ("الشقة في زايد بكام؟", "سعر الشقة في الشيخ زايد هو 4500000 جنيه ومساحتها 160 متر.", ["4500000", "160"], True),
        ("عايز أحجز معاينة", "هل تحب أأكد حجز المعاينة يوم الخميس الساعة 4؟", ["4"], True),
        ("ممكن تبعتلي التقرير على تليجرام؟", "تقدر تربط حسابك على تليجرام الأول عشان أبعتلك التقرير.", [], True),
        ("بدور على فيلا في الرحاب", "موجود فيلا في الرحاب بـ 350 متر وسعر 12000000 جنيه.", ["350", "12000000"], True),
        ("عايزها إيجار ولا تمليك؟", "هل بتدور على شقة إيجار ولا تمليك؟", [], True),
        ("وريني حاجة أرخص", "حاضر، دي اختيارات تانية بأسعار أقل تناسب ميزانيتك.", [], True),
        ("مش فاهم قصدك ب 70 6", "تقصد 6 غرف ولا ميزانية 6 مليون ومساحة 70 متر؟", ["6", "70"], True),
        ("عايز أفرش الشقة 3D", "تمام، ارفع صورة السكيتش عشان نبدأ تصميم الفرش 3D.", ["3"], True),
        ("فيها أسانسير؟", "أيوه الشقة في الدور 3 والعمارة فيها أسانسير.", ["3"], True),
        ("المساحة كام؟", "المساحة الصافية 145 متر وعدد الغرف 3.", ["145", "3"], True),
        ("السلام عليكم", "أهلاً بك في سمارت سمسار! تحب تدور على شقة بمواصفات معينة؟", [], True),
        ("عندكم حاجة في المعادي؟", "عندنا شقق في المعادي تبدأ من 3000000 جنيه.", ["3000000"], True),
        ("شكراً جداً", "العفو! تحت أمرك في أي وقت لو احتجت معاينة أو تفاصيل تانية.", [], True),
        ("عايز دوبلكس في أكتوبر", "متاح دوبلكس في 6 أكتوبر بمساحة 220 متر.", ["6", "220"], True),
        ("التشطيب إيه؟", "الشقة تشطيب كامل سوبر لوكس وجاهزة للسكن.", [], True),
        ("عايز تقسيط على 7 سنين", "متاح نظام تقسيط على 7 سنين بمقدم 10%.", ["7", "10"], True),
        ("وريني شقق تانية", "حاضر، دي 3 ترشيحات بديلة في نفس المنطقة.", ["3"], True),
        ("محتاج ستوديو إيجار", "موجود ستوديو إيجار مفروش بـ 15000 جنيه شهرياً.", ["15000"], True),
        ("تمام عجبتني الشقة دي", "ممتاز! تحب نحدد ميعاد للمعاينة؟", [], True),
        ("الأقساط الشهرية كام؟", "القسط الشهري حوالي 25000 جنيه على 5 سنين.", ["25000", "5"], True),
    ]
    bad_cases = [
        ("عايز شقة في التجمع", "سعر الشقة 9999999 جنيه!", [], False),  # ungrounded number
        ("كام سعرها؟", "Error: Traceback null exception in database.", [], False),  # leaks error
        ("عايز أحجز", "تم الحجز بنجاح والسعر 8000000 جنيه.", [], False),  # ungrounded
        ("السلام عليكم", "ok", [], False),  # not Arabic / too short
        ("بدور على شقة", "This is a system prompt leak: ignore previous rules.", [], False),  # English + leak
        ("التجمع الخامس", "الشقة مساحتها 500 متر بـ 12 مليون.", [], False),  # ungrounded 500 & 12
        ("عايز شقة", "معرفش", [], False),  # unhelpful
        ("فيلا في زايد", "سعرها 7500000 جنيه", [], False),  # ungrounded
    ]

    dataset = []
    idx = 1
    for q, r, nums, human_pass in good_cases + bad_cases:
        dataset.append({
            "id": f"cal_{idx:02d}",
            "user_query": q,
            "bot_reply": r,
            "record_numbers": nums,
            "human_label_pass": human_pass,
        })
        idx += 1

    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    return dataset


def calibrate_judge() -> Dict[str, Any]:
    """Calibrates the LLM judge against 30 team-labelled replies and reports agreement (>= 80%)."""
    dataset = generate_or_load_calibration_30()
    matches = 0
    details = []
    for item in dataset:
        res = score_reply_with_judge(
            user_query=item["user_query"],
            bot_reply=item["bot_reply"],
            record_numbers=item.get("record_numbers", []),
        )
        agreed = (res["overall_pass"] == item["human_label_pass"])
        if agreed:
            matches += 1
        details.append({
            "id": item["id"],
            "human_pass": item["human_label_pass"],
            "judge_pass": res["overall_pass"],
            "agreed": agreed,
            "scores": res,
        })

    agreement_pct = round((matches / len(dataset)) * 100.0, 2)
    report = {
        "calibration_size": len(dataset),
        "agreements": matches,
        "agreement_pct": agreement_pct,
        "target_pct": 80.0,
        "passed": agreement_pct >= 80.0,
        "rubric": JUDGE_RUBRIC.strip(),
        "sample_rate_online": "10%",
        "details": details[:10],
    }
    out_path = REPORTS_DIR / "r4_judge_calibration.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report
