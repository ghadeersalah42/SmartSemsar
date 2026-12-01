"""
Unit Tests for Round 4.4 Observability & Evaluation (4.1 - 4.7)
"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langsmith_ops.tracer import trace_full_session, follow_session_by_id
from langsmith_ops.dashboard import compute_ai_dashboard
from langsmith_ops.alerts import fire_all_alerts_demo
from langsmith_ops.online_eval import calibrate_judge, score_reply_with_judge
from langsmith_ops.eval_gates import run_all_evaluation_gates, demonstrate_blocked_gate
from langsmith_ops.journey_cost import compute_full_journey_cost
from langsmith_ops.feedback import seed_5_feedback_events, get_review_queue


class TestR4Observability(unittest.TestCase):

    def test_4_1_end_to_end_session_and_pii_masking(self):
        sid = "r4_unit_sess_01"
        with trace_full_session(session_id=sid, user_query="اسمي كريم رقمي 01099887766 عايز شقة") as ctx:
            ctx.record_stage("speech_asr", "v1.0.0", "large-v3-turbo", 320.0, step_type="speech")
            ctx.record_stage("input_guard", "v1.1.0", "openai/gpt-oss-20b", 110.0, ttft_ms=110.0, input_tokens=200, output_tokens=12)
            ctx.record_stage("telegram_send_report", "n/a", "telegram_bot_api", 95.0, step_type="tool")

        rec = follow_session_by_id(sid)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["stages_count"], 3)
        self.assertNotIn("01099887766", rec["user_query"])
        self.assertIn("config_version", rec)

    def test_4_2_ai_dashboard_and_slos(self):
        dash = compute_ai_dashboard()
        self.assertGreater(dash["total_sessions"], 0)
        self.assertIn("slo_status", dash)
        self.assertIn("per_stage_latency", dash)
        self.assertIn("rates", dash)

    def test_4_3_four_ops_alerts_fire(self):
        fired = fire_all_alerts_demo()
        rule_ids = {a["rule_id"] for a in fired}
        self.assertEqual(rule_ids, {"SLO_BREACH", "FALLBACK_STORM", "ATTACK_SPIKE", "DAILY_COST_ABOVE_BUDGET"})

    def test_4_4_online_judge_calibration_above_80_pct(self):
        cal = calibrate_judge()
        self.assertEqual(cal["calibration_size"], 30)
        self.assertGreaterEqual(cal["agreement_pct"], 80.0)
        self.assertTrue(cal["passed"])

    def test_4_5_evaluation_gates_block_regression_and_grounding_errors(self):
        res = demonstrate_blocked_gate()
        self.assertEqual(res["current_production_gate"]["gate_verdict"], "PASS")
        self.assertEqual(res["deliberately_blocked_candidate"]["gate_verdict"], "BLOCKED")
        self.assertEqual(len(res["current_production_gate"]["suites"]), 6)

    def test_4_6_full_journey_cost_egp(self):
        jc = compute_full_journey_cost()
        self.assertEqual(len(jc["breakdown"]), 5)
        self.assertLess(jc["measured_full_journey_egp"], jc["round1_estimate_egp"])

    def test_4_7_user_feedback_and_review_queue(self):
        fb = seed_5_feedback_events()
        self.assertEqual(fb["total_feedback_events"], 5)
        self.assertGreater(len(get_review_queue()), 0)


if __name__ == "__main__":
    unittest.main()
