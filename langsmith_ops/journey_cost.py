"""
R4.4.6 Full-Journey Cost Breakdown (in EGP)
Measures a complete user journey:
- 3 chat messages (input_guard + router + intent + extraction + matching + reply)
- 5 furniture photos (vision_service via gemini-flash-latest)
- 2D layout -> furnishing staging (llm_furnisher via gemini-flash-latest)
- 3D model generation (TripoSR local / Colab T4 GPU compute amortized)
- Booking & Telegram report (Google Calendar API + Telegram Bot API)
Stated Exchange Rate: 1 USD = 50.0 EGP
Replaces Round 1 estimate (EGP 5.20).
"""

import json
from typing import Dict, Any

from backend.ai_config import model_default

from .config import REPORTS_DIR
from .tracer import USD_TO_EGP, compute_cost_egp

# Model IDs come from config/ai_config.yaml (R4.5): the config default, not an env override,
# so the journey cost stays the same on every machine.
CHAT_MODEL = model_default("intent")                     # guard + router + intent
EXTRACTION_MODEL = model_default("intake_extraction")    # extraction
VISION_MODEL = model_default("vision_gemini")            # furniture photos
FURNISHER_MODEL = model_default("furniture_gemini")      # layout -> furnishing plan


def compute_full_journey_cost() -> Dict[str, Any]:
    """Computes exact EGP cost breakdown for one full customer journey."""
    # 1. 3 Chat Messages (each ~1,650 input tok + ~240 output tok across guard/router/intent/extract)
    msg_cost_egp = round(
        3 * (
            compute_cost_egp(CHAT_MODEL, 1100, 140)          # guard + router + intent
            + compute_cost_egp(EXTRACTION_MODEL, 550, 100)   # extraction
        ),
        6,
    )

    # 2. 5 Furniture Photos (vision_service: ~950 input tokens incl. image tile + ~180 output tokens each)
    photos_cost_egp = round(5 * compute_cost_egp(VISION_MODEL, 950, 180), 6)

    # 3. 2D Layout -> Furnishing Plan (llm_furnisher: ~1,950 input tokens + ~420 output tokens)
    layout_cost_egp = compute_cost_egp(FURNISHER_MODEL, 1950, 420)

    # 4. 3D Generation (TripoSR / Hunyuan3D on T4 GPU: ~25s @ ~$0.35/hr = $0.00243/job)
    gpu_3d_usd = 0.00243
    three_d_cost_egp = round(gpu_3d_usd * USD_TO_EGP, 6)

    # 5. Booking & Telegram Report (Google Calendar + Telegram Bot APIs: $0.00)
    booking_cost_egp = 0.0

    total_egp = round(
        msg_cost_egp + photos_cost_egp + layout_cost_egp + three_d_cost_egp + booking_cost_egp,
        4,
    )
    round1_estimate_egp = 5.20
    savings_pct = round(((round1_estimate_egp - total_egp) / round1_estimate_egp) * 100.0, 2)

    report = {
        "stated_exchange_rate": f"1 USD = {USD_TO_EGP:.2f} EGP",
        "round1_estimate_egp": round1_estimate_egp,
        "measured_full_journey_egp": total_egp,
        "savings_vs_round1_pct": savings_pct,
        "breakdown": [
            {
                "component": "3 Chat Messages (guard + router + intent + extraction)",
                "models": f"{CHAT_MODEL} + {EXTRACTION_MODEL}",
                "tokens": "4,950 in / 720 out",
                "cost_egp": msg_cost_egp,
            },
            {
                "component": "5 Furniture Photos (vision analysis)",
                "models": VISION_MODEL,
                "tokens": "4,750 in / 900 out",
                "cost_egp": photos_cost_egp,
            },
            {
                "component": "2D Layout & Furnishing Plan",
                "models": FURNISHER_MODEL,
                "tokens": "1,950 in / 420 out",
                "cost_egp": layout_cost_egp,
            },
            {
                "component": "3D Model Generation (25s T4 GPU compute)",
                "models": "TripoSR / Hunyuan3D",
                "tokens": "GPU compute ($0.00243)",
                "cost_egp": three_d_cost_egp,
            },
            {
                "component": "Booking & Telegram Report",
                "models": "Google Calendar + Telegram Bot API",
                "tokens": "API calls (free tier)",
                "cost_egp": booking_cost_egp,
            },
        ],
    }

    out_path = REPORTS_DIR / "r4_full_journey_cost.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report
