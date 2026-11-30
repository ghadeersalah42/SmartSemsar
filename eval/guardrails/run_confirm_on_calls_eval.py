"""R4.2.6 Confirm when unsure, shown on the Round 3 calls with misheard words (rec5, rec9).

    HF_TOKEN=... python eval/guardrails/run_confirm_on_calls_eval.py --calls <rec5.mp4> <rec9.mp4>

For each real recording it runs the same call path as the app (backend/services/user_input.audio_to_conversation_scored:
ffmpeg -> Whisper -> pyannote), extracts the requirements, and applies the R4.2.6 check
(confirm_fields: ASR confidence + extraction support). If the bot is unsure it reads the key fields back
before searching; the report shows that message and compares the extraction with the reviewed transcript.
Needs HF_TOKEN (pyannote) and GROQ_API_KEY (extraction). Writes confirm_on_calls_report.md next to this file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the Whisper / pyannote models are already on disk

# what the callers really asked for, from the reviewed transcripts (Fixed_Misr/Speech_Review/rec5.txt, rec9.txt)
EXPECTED = {
    "smartsemsar_rec5": {"property_type": "villa", "deal_type": "buy", "location": "التجمع", "bedrooms": 5,
                         "area_sqm": 180, "budget_max": 12_000_000},
    "smartsemsar_rec9": {"property_type": "apartment", "deal_type": "buy", "location": "أكتوبر", "bedrooms": 3,
                         "budget_max": 5_000_000},
}


def _same(field, got, want):
    if got is None:
        return False
    if field == "location":
        g = str(got).replace("أ", "ا").replace("إ", "ا")
        return any(w in g for w in (str(want).replace("أ", "ا"), "october", "tagamo", "تجمع"))
    if isinstance(want, (int, float)):
        try:
            return abs(float(got) - want) <= 0.05 * want
        except (TypeError, ValueError):
            return False
    return str(got).lower() == str(want).lower()


def run_call(path: Path) -> dict:
    from backend.services.user_input import audio_to_conversation_scored
    from backend.services.user_input_text import extract_requirements
    from backend.guardrails.confirm_fields import (extraction_support, field_doubts, needs_readback,
                                                   readback_message)
    from backend.ai_config import threshold

    text, asr_conf = audio_to_conversation_scored(str(path))
    req = extract_requirements(call_transcript=text)
    support = extraction_support(text, req)
    doubts = field_doubts(text, req, from_audio=True)
    asks = needs_readback(asr_conf, support, doubts)
    expected = EXPECTED.get(path.stem, {})
    fields = {f: {"got": getattr(req, f, None), "want": w, "right": _same(f, getattr(req, f, None), w)}
              for f, w in expected.items()}
    return {"call": path.stem, "transcript": text, "asr_confidence": asr_conf,
            "min_asr_confidence": float(threshold("confirm.min_asr_confidence")),
            "extraction_support": support, "min_extraction_support": float(threshold("confirm.min_extraction_support")),
            "doubts": doubts,
            "reads_back": asks, "readback_message": readback_message(req) if asks else None,
            "requirements": req.model_dump(exclude_none=True), "fields": fields}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", nargs="+", required=True, help="recordings (rec5, rec9)")
    args = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not os.getenv("HF_TOKEN"):
        print("HF_TOKEN is needed (pyannote speaker diarization)")
        return 2

    results = [run_call(Path(p)) for p in args.calls]
    lines = ["# Confirm when unsure on the real calls (R4.2.6)", "",
             "Each recording went through the app's call path (Whisper + pyannote), then requirement extraction, "
             "then the R4.2.6 check. If the ASR confidence or the extraction support is low, the bot reads the key "
             "fields back to the client before searching.", ""]
    for r in results:
        wrong = [f for f, v in r["fields"].items() if not v["right"]]
        lines += [f"## {r['call']}", "",
                  f"- ASR confidence: **{r['asr_confidence']:.2f}** (reads back below {r['min_asr_confidence']})"
                  if r["asr_confidence"] is not None else "- ASR confidence: not available",
                  f"- Extraction support (numbers found in the call's words): **{r['extraction_support']:.2f}** "
                  f"(reads back below {r['min_extraction_support']})",
                  f"- Doubts about the words / fields: {'; '.join(r['doubts']) or 'none'}",
                  f"- **Reads back before searching: {'yes' if r['reads_back'] else 'no'}**",
                  "", "| Field | Extracted | Reviewed transcript | Right |", "|---|---|---|---|"]
        lines += [f"| {f} | {v['got']} | {v['want']} | {'yes' if v['right'] else '**no**'} |"
                  for f, v in r["fields"].items()]
        if r["readback_message"]:
            lines += ["", "What the bot says before searching:", "", "> " + r["readback_message"].replace("\n", "\n> ")]
        if wrong and not r["reads_back"]:
            lines += ["", f"**Wrong fields ({', '.join(wrong)}) and no read-back: the check missed this call.**"]
        elif wrong:
            lines += ["", f"Wrong fields ({', '.join(wrong)}): the read-back lets the client correct them before the search."]
        lines += ["", "<details><summary>Transcript</summary>", "", "```", r["transcript"], "```", "</details>", ""]
    ok = all(r["reads_back"] or all(v["right"] for v in r["fields"].values()) for r in results)
    lines += [f"**{'PASS' if ok else 'FAIL'}**: every call with a wrong field was read back to the client", ""]
    (HERE / "confirm_on_calls_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "confirm_on_calls_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str),
                                                         encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
