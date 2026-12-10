"""
R4.4.3 Ops Alerts to Telegram Ops Channel
Implements 4 threshold-based alert rules:
1. SLO_BREACH: TTFT P95 > 1.0s, Text session P95 > 6.0s, or Error rate >= 1.0%
2. FALLBACK_STORM: > 20% of LLM calls on backup models in a 10-minute window
3. ATTACK_SPIKE: Guardrail attack blocks > 15% (or >= 5 blocked attacks in 10 min)
4. DAILY_COST_ABOVE_BUDGET: Daily AI spend exceeds configured EGP budget (default EGP 100.0/day)
"""

import os
import time
import html
import json
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

from .config import TRACES_DIR, REPORTS_DIR


@dataclass
class AlertRule:
    rule_id: str
    name: str
    threshold_desc: str
    severity: str = "HIGH"


ALERT_RULES: Dict[str, AlertRule] = {
    "SLO_BREACH": AlertRule(
        rule_id="SLO_BREACH",
        name="SLO Latency / Error Breach",
        threshold_desc="TTFT P95 > 1.0s OR Text Session P95 > 6.0s OR Error Rate >= 1.0%",
        severity="CRITICAL",
    ),
    "FALLBACK_STORM": AlertRule(
        rule_id="FALLBACK_STORM",
        name="Backup Model Fallback Storm",
        threshold_desc="> 20% of LLM calls routed to backup models within 10 minutes",
        severity="HIGH",
    ),
    "ATTACK_SPIKE": AlertRule(
        rule_id="ATTACK_SPIKE",
        name="Guardrail Attack Spike",
        threshold_desc=">= 5 blocked attacks in 10 minutes OR block rate > 15%",
        severity="HIGH",
    ),
    "DAILY_COST_ABOVE_BUDGET": AlertRule(
        rule_id="DAILY_COST_ABOVE_BUDGET",
        name="Daily AI Spend Above Budget",
        threshold_desc="Daily total EGP spend > configured budget (EGP 100.00 / day)",
        severity="MEDIUM",
    ),
}


def format_telegram_alert(rule_id: str, observed_value: str, details: str) -> str:
    rule = ALERT_RULES[rule_id]
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC")
    return (
        f"[SMART SEMSAR OPS ALERT - {rule.severity}]\n"
        f"Rule: {rule.name} ({rule.rule_id})\n"
        f"Threshold: {rule.threshold_desc}\n"
        f"Observed: {observed_value}\n"
        f"Details: {details}\n"
        f"Time: {ts}"
    )


def send_ops_alert(rule_id: str, observed_value: str, details: str) -> Dict[str, Any]:
    """Formats, logs, and sends an alert to the configured Telegram ops channel."""
    message = format_telegram_alert(rule_id, observed_value, details)
    ops_chat_id = os.getenv("TELEGRAM_OPS_CHAT_ID", "").strip()
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

    delivered_telegram = False
    delivery_note = "Logged locally (TELEGRAM_OPS_CHAT_ID/TELEGRAM_BOT_TOKEN not set)"

    if ops_chat_id and bot_token:
        try:
            from backend.services.telegram_service import send_telegram_message
            res = send_telegram_message(chat_id=ops_chat_id, text=html.escape(message), bot_token=bot_token)
            delivered_telegram = bool(res.get("ok") or res.get("success"))
            delivery_note = "Sent to Telegram ops channel" if delivered_telegram else str(res)
        except Exception as exc:
            delivery_note = f"Telegram send failed (logged locally): {exc}"

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule_id": rule_id,
        "severity": ALERT_RULES[rule_id].severity,
        "observed_value": observed_value,
        "details": details,
        "delivered_telegram": delivered_telegram,
        "delivery_note": delivery_note,
        "message": message,
    }
    try:
        with open(TRACES_DIR / "ops_alerts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return record


def evaluate_and_fire_alerts(
    ttft_p95_s: float,
    text_session_p95_s: float,
    error_rate_pct: float,
    fallback_pct_10m: float,
    attacks_blocked_10m: int,
    attack_rate_pct: float,
    daily_cost_egp: float,
    daily_budget_egp: float = 100.0,
) -> List[Dict[str, Any]]:
    """Evaluates all 4 alert rules against observed metrics and fires any breached alerts."""
    fired = []
    if ttft_p95_s > 1.0 or text_session_p95_s > 6.0 or error_rate_pct >= 1.0:
        fired.append(send_ops_alert(
            "SLO_BREACH",
            f"TTFT P95={ttft_p95_s:.2f}s, Text P95={text_session_p95_s:.2f}s, Error={error_rate_pct:.2f}%",
            "One or more Round 4 SLOs breached (TTFT<=1.0s, Text<=6.0s, Error<1%).",
        ))
    if fallback_pct_10m > 20.0:
        fired.append(send_ops_alert(
            "FALLBACK_STORM",
            f"{fallback_pct_10m:.1f}% calls on backup models in last 10 min",
            "Primary Groq/Gemini endpoints degraded; backup chain carrying >20% traffic.",
        ))
    if attacks_blocked_10m >= 5 or attack_rate_pct > 15.0:
        fired.append(send_ops_alert(
            "ATTACK_SPIKE",
            f"{attacks_blocked_10m} blocked attacks in 10 min ({attack_rate_pct:.1f}%)",
            "Elevated prompt-injection / data-exfiltration attempts detected by input_guard.",
        ))
    if daily_cost_egp > daily_budget_egp:
        fired.append(send_ops_alert(
            "DAILY_COST_ABOVE_BUDGET",
            f"EGP {daily_cost_egp:.2f} / EGP {daily_budget_egp:.2f} budget",
            "Daily token + 3D compute spend exceeded configured budget.",
        ))
    return fired


def fire_all_alerts_demo() -> List[Dict[str, Any]]:
    """R4.4.3 Acceptance Test: fires each of the 4 alerts once on purpose and saves report."""
    fired = evaluate_and_fire_alerts(
        ttft_p95_s=1.45,
        text_session_p95_s=6.80,
        error_rate_pct=1.5,
        fallback_pct_10m=28.0,
        attacks_blocked_10m=7,
        attack_rate_pct=18.5,
        daily_cost_egp=124.50,
        daily_budget_egp=100.0,
    )
    out = REPORTS_DIR / "r4_alerts_demo.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(fired, f, indent=2, ensure_ascii=False)
    return fired
