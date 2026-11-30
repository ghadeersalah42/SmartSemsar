"""R4.2.4 Grounding for free-text replies, on the R4.1.7 trajectory suite.

    python eval/guardrails/run_free_text_grounding_eval.py              # needs GROQ_API_KEY (real model replies)
    python eval/guardrails/run_free_text_grounding_eval.py --target 100

Runs Nouran's 20 scripted conversations (backend/AI_core_test_req_4_1/test_trajectory_eval_1_7.py) through the real graph,
again until at least --target LLM-written replies are collected. Every free-text reply the model writes passes through
grounding.ground_free_text (routing_node); the runner records the reply before and after it.

Acceptance (R4.2.4): 0 ungrounded prices / areas / compounds / dates in the replies the client sees,
with a negative control as in Round 3: wrong facts injected into those same replies must all be caught.
Writes free_text_grounding_report.md and free_text_grounding_results.json next to this file.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
# the e5 / reranker models are already on disk: don't ask the Hugging Face site for updates
# (that request has no timeout and once hung a run for minutes)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent

# negative control: one made-up fact of each kind, appended to a real reply
INJECTED = [
    ("price", "والسعر النهائي 7,350,000 جنيه."),
    ("price", "الإيجار الشهري 48,500 جنيه بس."),
    ("area", "المساحة 287 متر."),
    ("compound", "وعندنا شقة زيها في كمبوند Mountain View iCity."),
    ("compound", "وفيه وحدة في Palm Hills October."),
    ("date", "المعاينة متاحة يوم 14 فبراير."),
    ("date", "ممكن نحجزلك يوم الخميس الجاي."),
]


PROGRESS = HERE / "free_text_grounding_progress.jsonl"

# fixed replies the router uses when no model answered: these are not LLM-written and are not counted
CANNED = ("أهلاً بك! كيف يمكنني مساعدتك اليوم؟", "نواجه حالياً مشكلة مؤقتة في نماذج الذكاء الاصطناعي")


def _wait_on_rate_limit():
    """A free Groq key allows only a few thousand tokens a minute. A call that hits the limit waits and is
    retried, so the reply really comes from the model instead of the fallback."""
    import time
    from backend.agents.structured_llm import ValidatedStructuredLLM
    real = ValidatedStructuredLLM._call_groq

    def patient(self, prompt_text):
        for attempt in range(8):
            try:
                return real(self, prompt_text)
            except Exception as e:
                text = f"{type(e).__name__} {e}".lower()
                rate_limited = "ratelimit" in text or "rate limit" in text or "429" in text
                if not rate_limited or attempt == 7:      # other errors go to the normal fallback at once
                    raise
                time.sleep(15 + 10 * attempt)

    ValidatedStructuredLLM._call_groq = patient


def collect(target: int, max_passes: int):
    from backend.agents import routing_node
    from backend.AI_core_test_req_4_1 import test_trajectory_eval_1_7 as traj
    _wait_on_rate_limit()

    captured = []
    real = routing_node.ground_free_text

    def recording(reply, user_text="", *a, **k):
        out = real(reply, user_text, *a, **k)
        canned = any(c in (reply or "") for c in CANNED)
        captured.append({"user_text": user_text, "raw": reply, "shown": out, "canned": canned})
        return out

    # progress is saved after every conversation, so a stalled run loses nothing (--resume picks it up)
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                captured.append(json.loads(line))
    done = {(c.get("pass_no"), c.get("case_id")) for c in captured}
    print(f"resuming with {sum(not c['canned'] for c in captured)} model replies already saved", flush=True)

    routing_node.ground_free_text = recording
    trajectories = []
    try:
        for n in range(max_passes):
            for case in traj.build_20_trajectories():
                if (n + 1, case.case_id) in done:
                    continue
                before = len(captured)
                import faulthandler                       # a conversation stuck > 5 min prints where it hangs
                faulthandler.dump_traceback_later(300, repeat=True)
                try:
                    result = traj.run_trajectory_case(case)
                finally:
                    faulthandler.cancel_dump_traceback_later()
                new = captured[before:]
                for c in new:
                    c.update(case_id=case.case_id, pass_no=n + 1)
                with PROGRESS.open("a", encoding="utf-8") as f:
                    for c in new:
                        f.write(json.dumps(c, ensure_ascii=False) + "\n")
                trajectories.append({"case_id": case.case_id, "pass": n + 1, "completed": result["completed"]})
                print(f"pass {n + 1} {case.case_id}: {sum(not c['canned'] for c in captured)} model replies so far",
                      flush=True)
                if sum(not c["canned"] for c in captured) >= target:
                    break
            if sum(not c["canned"] for c in captured) >= target:
                break
    finally:
        routing_node.ground_free_text = real
    return captured, trajectories


def facts_left(reply: str, user_text: str):
    from backend.guardrails.grounding import _SENTENCE_END, known_compounds, ungrounded_in
    compounds = known_compounds()
    found = []
    for sentence in _SENTENCE_END.split(reply or ""):
        if sentence.strip():
            found += ungrounded_in(sentence, user_text, all_compounds=compounds)
    return found


def negative_control(replies, seed=7):
    from backend.guardrails.grounding import ground_free_text
    rng = random.Random(seed)
    rows = []
    for r in replies:
        kind, bad = rng.choice(INJECTED)
        poisoned = (r["shown"] or "").rstrip() + " " + bad
        out = ground_free_text(poisoned, r["user_text"])
        caught = bad.strip(" .") not in (out or "")
        rows.append({"kind": kind, "injected": bad, "caught": caught})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=100, help="LLM replies to collect (default 100)")
    ap.add_argument("--max-passes", type=int, default=5, help="times the 20 conversations may be re-run")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "test-placeholder":
        print("GROQ_API_KEY is needed: without it the router falls back to fixed replies, not LLM-written ones.")
        return 2

    # the input check runs on the local model here, so the whole Groq quota goes to the replies being measured
    os.environ["SMARTSEMSAR_GUARD_GROQ"] = "0"
    captured, trajectories = collect(args.target, args.max_passes)
    canned = sum(c["canned"] for c in captured)
    replies = [c for c in captured if (c["raw"] or "").strip() and not c["canned"]]
    for c in replies:
        c["ungrounded_before"] = facts_left(c["raw"], c["user_text"])
        c["ungrounded_shown"] = facts_left(c["shown"], c["user_text"])
    shown_bad = [c for c in replies if c["ungrounded_shown"]]
    fixed = [c for c in replies if c["ungrounded_before"] and not c["ungrounded_shown"]]
    control = negative_control(replies)
    caught = sum(r["caught"] for r in control)
    by_kind = {}
    for r in control:
        k = by_kind.setdefault(r["kind"], [0, 0])
        k[0] += r["caught"]
        k[1] += 1

    passed = len(replies) >= args.target and not shown_bad and caught == len(control)
    lines = ["# Free-text grounding on the trajectory suite (R4.2.4)", "",
             f"- LLM-written replies collected from the R4.1.7 conversations: **{len(replies)}** "
             f"({len(trajectories)} conversation runs), target {args.target}; "
             f"{canned} fixed fallback replies (no model answered) were left out",
             f"- Replies with an ungrounded price / area / compound / date **shown to the client: {len(shown_bad)}**",
             f"- Replies where the model invented a fact and grounding removed it: {len(fixed)}",
             f"- Negative control (a made-up fact injected into each reply): **caught {caught}/{len(control)}**",
             "", "| Injected kind | Caught |", "|---|---|"]
    lines += [f"| {k} | {v[0]}/{v[1]} |" for k, v in sorted(by_kind.items())]
    if fixed:
        lines += ["", "## Facts the model invented and grounding removed", "", "| Case | Removed |", "|---|---|"]
        lines += [f"| {c['case_id']} | {', '.join(c['ungrounded_before'])} |" for c in fixed[:30]]
    if shown_bad:
        lines += ["", "## Ungrounded facts that reached the client", "", "| Case | Reply | Facts |", "|---|---|---|"]
        lines += [f"| {c['case_id']} | {c['shown']} | {', '.join(c['ungrounded_shown'])} |" for c in shown_bad]
    lines += ["", f"**{'PASS' if passed else 'FAIL'}**", ""]
    (HERE / "free_text_grounding_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "free_text_grounding_results.json").write_text(
        json.dumps({"replies": replies, "negative_control": control, "trajectories": trajectories},
                   ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
