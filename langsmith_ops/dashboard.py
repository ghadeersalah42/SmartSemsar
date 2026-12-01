"""
R4.4.2 AI Dashboard & SLO Aggregator
Computes from session traces:
- P50 / P95 / P99 latency per stage
- SLO compliance (TTFT P95 <= 1.0s, Text session P95 <= 6.0s, Error rate < 1%)
- Error rate, Fallback rate (with model breakdown), Guardrail block rate, Clarification rate
- Tokens and EGP per session
"""

import json
import math
from collections import Counter
from typing import Dict, Any, List, Optional

from .config import TRACES_DIR, REPORTS_DIR


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] * (c - k) + s[c] * (k - f), 2)


def load_session_traces(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    path = TRACES_DIR / "session_traces.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
    return records[-limit:] if limit else records


def compute_ai_dashboard(sessions: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Builds the complete R4.4.2 AI Dashboard metrics & SLO scorecard."""
    if sessions is None:
        sessions = load_session_traces()

    total_sessions = len(sessions)
    if total_sessions == 0:
        return {"total_sessions": 0, "status": "NO_DATA"}

    stage_latencies: Dict[str, List[float]] = {}
    ttft_values_ms: List[float] = []
    text_session_ms: List[float] = []
    session_tokens: List[int] = []
    session_costs_egp: List[float] = []
    model_counts: Counter = Counter()

    error_sessions = 0
    fallback_calls = 0
    total_llm_calls = 0
    guardrail_blocks = 0
    clarifications = 0

    for sess in sessions:
        if sess.get("ended_in_error"):
            error_sessions += 1
        if sess.get("guardrail_blocked"):
            guardrail_blocks += 1
        if sess.get("clarification_asked"):
            clarifications += 1

        session_tokens.append(int(sess.get("total_tokens", 0)))
        session_costs_egp.append(float(sess.get("total_cost_egp", 0.0)))

        stages = sess.get("stages", [])
        has_3d = any(s.get("stage_name") in ("staging_3d", "llm_furnisher") for s in stages)
        text_ms = sum(
            float(s.get("latency_ms", 0.0))
            for s in stages
            if s.get("stage_name") not in ("staging_3d", "llm_furnisher")
        )
        text_session_ms.append(text_ms if text_ms > 0 else float(sess.get("total_stage_ms", 0.0)))

        for st in stages:
            sname = st.get("stage_name") or st.get("stage") or "unknown"
            stage_latencies.setdefault(sname, []).append(float(st.get("latency_ms", 0.0)))
            if st.get("ttft_ms") is not None and sname not in ("staging_3d", "llm_furnisher"):
                ttft_values_ms.append(float(st["ttft_ms"]))
            if st.get("step_type", "node") in ("node", "speech", "fallback") and st.get("model_answered") not in (None, "rule_based", "n/a"):
                total_llm_calls += 1
                model_counts[st.get("model_answered", "unknown")] += 1
                if st.get("fallback_used"):
                    fallback_calls += 1

    per_stage = {}
    for sname, lats in stage_latencies.items():
        per_stage[sname] = {
            "count": len(lats),
            "p50_ms": _percentile(lats, 50),
            "p95_ms": _percentile(lats, 95),
            "p99_ms": _percentile(lats, 99),
        }

    ttft_p95_s = round(_percentile(ttft_values_ms, 95) / 1000.0, 3) if ttft_values_ms else 0.0
    ttft_p50_s = round(_percentile(ttft_values_ms, 50) / 1000.0, 3) if ttft_values_ms else 0.0
    text_p50_s = round(_percentile(text_session_ms, 50) / 1000.0, 3)
    text_p95_s = round(_percentile(text_session_ms, 95) / 1000.0, 3)
    text_p99_s = round(_percentile(text_session_ms, 99) / 1000.0, 3)

    error_rate_pct = round((error_sessions / total_sessions) * 100.0, 2)
    fallback_rate_pct = round((fallback_calls / max(1, total_llm_calls)) * 100.0, 2)
    guardrail_block_rate_pct = round((guardrail_blocks / total_sessions) * 100.0, 2)
    clarification_rate_pct = round((clarifications / total_sessions) * 100.0, 2)

    avg_tokens = round(sum(session_tokens) / total_sessions, 1)
    avg_cost_egp = round(sum(session_costs_egp) / total_sessions, 4)

    slo_status = {
        "ttft_chat": {
            "target": "P95 <= 1.0 s",
            "measured_p50_s": ttft_p50_s,
            "measured_p95_s": ttft_p95_s,
            "pass": ttft_p95_s <= 1.0,
        },
        "text_session_no_3d": {
            "target": "P95 <= 6.0 s",
            "measured_p50_s": text_p50_s,
            "measured_p95_s": text_p95_s,
            "measured_p99_s": text_p99_s,
            "pass": text_p95_s <= 6.0,
        },
        "error_rate": {
            "target": "< 1.0 %",
            "measured_pct": error_rate_pct,
            "pass": error_rate_pct < 1.0,
        },
    }

    dashboard = {
        "total_sessions": total_sessions,
        "slo_status": slo_status,
        "per_stage_latency": per_stage,
        "rates": {
            "error_rate_pct": error_rate_pct,
            "fallback_rate_pct": fallback_rate_pct,
            "guardrail_block_rate_pct": guardrail_block_rate_pct,
            "clarification_rate_pct": clarification_rate_pct,
        },
        "models_answered_breakdown": dict(model_counts),
        "tokens_and_cost": {
            "avg_tokens_per_session": avg_tokens,
            "avg_cost_egp_per_session": avg_cost_egp,
            "total_cost_egp": round(sum(session_costs_egp), 4),
        },
    }

    out_path = REPORTS_DIR / "r4_ai_dashboard.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dashboard, f, indent=2, ensure_ascii=False)

    return dashboard
