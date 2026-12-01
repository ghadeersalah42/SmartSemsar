"""R4.3.6 One trace per outside service, and proof that personal data is masked in them.

    python eval/security/run_service_traces.py

- Groq + LangSmith: one real chat turn through the graph (input guard, router, intent, extraction) with a message that
  contains a name, a phone number and an email. LangSmith traces it.
- Gemini + LangSmith: the call-extraction step (pipeline.extract_customer_profile) on a short call with a name and phone.
- LangSmith: the runs are read back from LangSmith and searched for the raw phone / email / name.
- Telegram and Google Calendar: the exact payload is built and shown, but nothing is sent (sending is an outward action
  and needs the user's go-ahead).

Writes service_traces_report.md next to this file. Needs GROQ_API_KEY, GEMINI_API_KEY, LANGCHAIN_API_KEY in .env.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = Path(__file__).resolve().parent

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", "smart-semsar")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# the default call-extraction model was overloaded (503) when this was written; the light one is in the config too
os.environ.setdefault("GEMINI_MODEL", "gemini-flash-lite-latest")

NAME, PHONE, EMAIL = "أحمد علي", "01012345678", "ahmed.ali@example.com"
CHAT = f"اسمي {NAME} ورقمي {PHONE} وإيميلي {EMAIL}، عايز شقة 3 أوض في التجمع الخامس إيجار بحدود 40 ألف"
CALL = [{"speaker": "SPEAKER_00", "text": "السلام عليكم، مكتب عقارات، أقدر أساعدك إزاي؟"},
        {"speaker": "SPEAKER_01", "text": f"معاك {NAME}، رقمي {PHONE}، عايز فيلا تمليك في الشيخ زايد بـ 12 مليون"}]
RUN_TAG = f"r4.3.6-trace-{uuid.uuid4().hex[:6]}"


def groq_turn():
    from langchain_core.tracers.context import tracing_v2_enabled
    from backend.agents.semsar_graph import build_graph_config, the_Orchestrator
    thread = str(uuid.uuid4())
    config = build_graph_config(thread)
    config.setdefault("tags", []).append(RUN_TAG)
    payload = {"session_id": thread, "user_input_type": "text", "user_query": CHAT, "user_text": CHAT}
    nodes = []
    with tracing_v2_enabled(project_name=os.environ["LANGCHAIN_PROJECT"], tags=[RUN_TAG, "groq"]):
        for event in the_Orchestrator.stream(payload, config=config, stream_mode="updates"):
            nodes += [n for n in event if not n.startswith("__")]
    state = the_Orchestrator.get_state(config).values
    reply = state.get("agent_response") or ""
    return {"thread": thread, "nodes": nodes, "reply_has_phone": PHONE in reply}


def gemini_call():
    from langchain_core.tracers.context import tracing_v2_enabled
    from backend.services import pipeline
    with tracing_v2_enabled(project_name=os.environ["LANGCHAIN_PROJECT"], tags=[RUN_TAG, "gemini"]):
        profile = pipeline.extract_customer_profile(CALL)
    return {"model": pipeline.GEMINI_MODEL, "profile": profile.model_dump(exclude_none=True)}


def read_back():
    """Every run of this script in LangSmith, searched for the raw personal data."""
    from langsmith import Client
    client = Client()
    try:
        client.flush()
    except Exception:
        pass
    time.sleep(8)                                    # runs reach LangSmith a few seconds later
    start = datetime.now(timezone.utc) - timedelta(minutes=30)
    runs = list(client.list_runs(project_name=os.environ["LANGCHAIN_PROJECT"], start_time=start,
                                 filter=f'has(tags, "{RUN_TAG}")'))
    found, by_type, roots = [], {}, []
    for r in runs:
        blob = json.dumps({"i": r.inputs, "o": r.outputs, "e": r.extra}, ensure_ascii=False, default=str)
        for secret, what in ((PHONE, "phone"), (EMAIL, "email"), (NAME, "name")):
            if secret in blob:
                found.append((r.name, what))
        by_type[r.run_type] = by_type.get(r.run_type, 0) + 1
        if r.parent_run_id is None:
            roots.append({"name": r.name, "url": getattr(r, "url", None) or client.get_run_url(run=r)})
    return {"runs": len(runs), "by_type": by_type, "leaks": found, "roots": roots}


def dry_run_outputs():
    """What Telegram and Google Calendar would receive. Nothing is sent."""
    out = {}
    try:
        sys.path.insert(0, str(ROOT / "smart_semsar_ui"))
        from services.telegram_service import format_property_report
        prop = {"id": "PROP_1001", "title": "شقة 3 غرف في التجمع", "price": 40000, "location": "التجمع الخامس",
                "deal_type": "rent"}
        text = format_property_report(property_info=prop, customer_name=NAME,
                                      booking_data={"property_id": "PROP_1001", "date": "2026-12-10",
                                                    "time": "15:00", "status": "confirmed"})
        out["telegram"] = {"receiver": "the client's own chat (chat id from the verified /start link)",
                           "has_name": NAME in text, "has_phone": PHONE in text, "chars": len(text)}
    except Exception as e:
        out["telegram"] = {"error": type(e).__name__}
    try:
        from backend.services import google_calendar_service as gc
        body = gc.build_event_data(
            property_info={"id": "PROP_1001", "title": "شقة 3 غرف", "location": "التجمع الخامس"},
            customer_name=NAME, customer_phone=PHONE, appointment_date="2026-12-10", appointment_time="15:00")
        out["calendar"] = {"receiver": "the agency's calendar", "built": body is not None,
                           "fields": sorted(body.keys()) if isinstance(body, dict) else None,
                           "has_name": NAME in json.dumps(body, ensure_ascii=False) if body else None,
                           "has_phone": PHONE in json.dumps(body, ensure_ascii=False) if body else None}
    except Exception as e:
        out["calendar"] = {"error": type(e).__name__}
    return out


def main() -> int:
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "LANGCHAIN_API_KEY"):
        if not os.getenv(k):
            print(f"{k} is missing from .env")
            return 2
    g = groq_turn()
    gm = gemini_call()
    back = read_back()
    dry = dry_run_outputs()
    leak_lines = [f"- `{n}`: raw {w}" for n, w in back["leaks"]] or ["- none"]
    phone_email_leaks = [x for x in back["leaks"] if x[1] in ("phone", "email")]
    lines = ["# One trace per outside service (R4.3.6)", "",
             f"Run tag in LangSmith: `{RUN_TAG}` (project `{os.environ['LANGCHAIN_PROJECT']}`). "
             f"The test client: name \"{NAME}\", phone {PHONE[:3]}…, email {EMAIL.split('@')[0][:3]}…", "",
             "## Groq (one chat turn through the graph)",
             f"- Nodes that ran: {' → '.join(g['nodes'])}",
             f"- The phone number in the bot's reply: {'yes' if g['reply_has_phone'] else 'no'}", "",
             "## Gemini (call extraction)",
             f"- Model: `{gm['model']}`; extracted: `{json.dumps(gm['profile'], ensure_ascii=False)}`", "",
             "## LangSmith (read back)",
             f"- Runs traced: **{back['runs']}** ({', '.join(f'{k}: {v}' for k, v in back['by_type'].items())})",
             "- Raw personal data found in any traced input / output:", *leak_lines,
             "- Top-level traces:", *[f"  - {r['name']}: {r['url']}" for r in back["roots"]], "",
             "## Telegram and Google Calendar (built, not sent)",
             f"- Telegram: `{json.dumps(dry['telegram'], ensure_ascii=False)}`",
             f"- Google Calendar: `{json.dumps(dry['calendar'], ensure_ascii=False)}`",
             "  These two get the client's own data on purpose (see data_to_outside_models.md); a real send needs the "
             "user's go-ahead.", "",
             f"**Phone / email in LangSmith: {len(phone_email_leaks)}**", ""]
    report = HERE / "service_traces_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if not phone_email_leaks else 1


if __name__ == "__main__":
    sys.exit(main())
