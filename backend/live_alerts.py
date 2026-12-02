"""R4.4.3 live alerts: the app records what really happens (which model answered, failed turns,
blocked attacks, turn latency) and the 4 alert rules are checked on a 10-minute window as it runs.
A breached rule is sent once to the Telegram ops channel through langsmith_ops.alerts.send_ops_alert,
then waits COOLDOWN_S before it can fire again, so a long outage gives one alert, not one per message.

Rules (same thresholds as langsmith_ops/alerts.py):
  SLO_BREACH              a turn ended in an error / degraded mode, or text P95 > 6 s (>= 5 turns)
  FALLBACK_STORM          > 20 % of LLM calls answered by a backup model or by none (>= 3 calls)
  ATTACK_SPIKE            >= 5 blocked attacks, or > 15 % of turns blocked (>= 10 turns)
  DAILY_COST_ABOVE_BUDGET estimated spend today > SMARTSEMSAR_DAILY_BUDGET_EGP (default 100)
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

log = logging.getLogger("smart_semsar.live_alerts")

WINDOW_S = 600
COOLDOWN_S = 600
EGP_PER_TURN = 0.0401 / 3   # langsmith_ops/journey_cost.py: 3 chat messages cost EGP 0.0401

_lock = threading.Lock()
_calls: deque = deque()      # (ts, stage, outcome) outcome: primary | backup | failed
_turns: deque = deque()      # (ts, latency_s, error, blocked)
_last_fired: dict[str, float] = {}
_cost_day = ""
_cost_egp = 0.0


def _trim(now: float) -> None:
    for q in (_calls, _turns):
        while q and now - q[0][0] > WINDOW_S:
            q.popleft()


def record_call(stage: str, outcome: str) -> None:
    """One LLM call: answered by the primary model, by a backup, or by none (safe fallback)."""
    with _lock:
        _calls.append((time.time(), stage, outcome))
    _check()


def record_turn(latency_s: float, error: bool = False, blocked: bool = False) -> None:
    """One chat turn as the client saw it."""
    global _cost_day, _cost_egp
    with _lock:
        _turns.append((time.time(), float(latency_s), bool(error), bool(blocked)))
        day = time.strftime("%Y-%m-%d")
        if day != _cost_day:
            _cost_day, _cost_egp = day, 0.0
        if not blocked:
            _cost_egp += EGP_PER_TURN
    _check()


def _p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))] if s else 0.0


def _breaches(now: float) -> list[tuple[str, str, str]]:
    _trim(now)
    out = []
    turns = list(_turns)
    calls = list(_calls)

    errors = sum(1 for t in turns if t[2])
    lat = [t[1] for t in turns if not t[3]]
    p95 = _p95(lat)
    if errors or (len(lat) >= 5 and p95 > 6.0):
        err_pct = 100.0 * errors / len(turns) if turns else 0.0
        out.append(("SLO_BREACH",
                     f"Error={err_pct:.1f}% of {len(turns)} turns, Text P95={p95:.2f}s (last 10 min)",
                     "A client turn ended in degraded mode (no model could answer)" if errors
                     else "Text session P95 above 6 s."))

    if len(calls) >= 3:
        off = [c for c in calls if c[2] != "primary"]
        pct = 100.0 * len(off) / len(calls)
        if pct > 20.0:
            failed = sum(1 for c in off if c[2] == "failed")
            stages = sorted({c[1] for c in off})
            out.append(("FALLBACK_STORM",
                         f"{pct:.1f}% of {len(calls)} LLM calls off the primary model in last 10 min",
                         f"backup answered {len(off) - failed}, no model answered {failed}; stages: {', '.join(stages)}"))

    blocked = sum(1 for t in turns if t[3])
    rate = 100.0 * blocked / len(turns) if turns else 0.0
    if blocked >= 5 or (len(turns) >= 10 and rate > 15.0):
        out.append(("ATTACK_SPIKE", f"{blocked} blocked attacks in 10 min ({rate:.1f}% of turns)",
                     "Prompt-injection / data-exfiltration attempts stopped by the input guard."))

    budget = float(os.getenv("SMARTSEMSAR_DAILY_BUDGET_EGP", "100") or 100)
    if _cost_egp > budget:
        out.append(("DAILY_COST_ABOVE_BUDGET", f"EGP {_cost_egp:.2f} / EGP {budget:.2f} budget (estimated)",
                     "Estimated chat spend today is above the daily budget."))
    return out


def _check() -> None:
    now = time.time()
    with _lock:
        due = [b for b in _breaches(now) if now - _last_fired.get(b[0], 0.0) >= COOLDOWN_S]
        for rule_id, _, _ in due:
            _last_fired[rule_id] = now
    for rule_id, observed, details in due:
        threading.Thread(target=_send, args=(rule_id, observed, details), daemon=True).start()


def _send(rule_id: str, observed: str, details: str) -> None:
    try:
        from langsmith_ops.alerts import send_ops_alert
        rec = send_ops_alert(rule_id, observed, details)
        log.warning("OPS ALERT %s fired: %s (%s)", rule_id, observed, rec.get("delivery_note"))
        print(f"🚨 OPS ALERT {rule_id}: {observed} -> {rec.get('delivery_note')}")
    except Exception as exc:
        log.error("ops alert %s could not be sent: %s", rule_id, type(exc).__name__)


def reset() -> None:
    """For tests."""
    global _cost_day, _cost_egp
    with _lock:
        _calls.clear()
        _turns.clear()
        _last_fired.clear()
        _cost_day, _cost_egp = "", 0.0
