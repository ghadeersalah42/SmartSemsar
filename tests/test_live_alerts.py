"""R4.4.3 live alerts: the rules fire from what the app records, once per cooldown."""
import time

import pytest

from backend import live_alerts


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(live_alerts, "_send", lambda rule, observed, details: out.append((rule, observed)))

    class NowThread:                       # run the send inline so the test sees it
        def __init__(self, target, args, daemon):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(live_alerts.threading, "Thread", NowThread)
    live_alerts.reset()
    yield out
    live_alerts.reset()


def rules(sent):
    return [r for r, _ in sent]


def test_all_primary_fires_nothing(sent):
    for _ in range(10):
        live_alerts.record_call("router", "primary")
        live_alerts.record_turn(2.0)
    assert sent == []


def test_groq_down_fires_fallback_storm_once(sent):
    live_alerts.record_call("router", "primary")
    for _ in range(6):
        live_alerts.record_call("router", "backup")
    assert rules(sent) == ["FALLBACK_STORM"]          # cooldown: not one alert per call
    assert "% of" in sent[0][1]


def test_every_model_down_fires_slo_breach(sent):
    live_alerts.record_turn(3.0, error=True)
    assert "SLO_BREACH" in rules(sent)


def test_five_blocked_attacks_fire_attack_spike(sent):
    for _ in range(4):
        live_alerts.record_turn(0.5, blocked=True)
    assert "ATTACK_SPIKE" not in rules(sent)
    live_alerts.record_turn(0.5, blocked=True)
    assert rules(sent).count("ATTACK_SPIKE") == 1


def test_daily_cost_over_budget(sent, monkeypatch):
    monkeypatch.setenv("SMARTSEMSAR_DAILY_BUDGET_EGP", "0.02")
    live_alerts.record_turn(1.0)
    live_alerts.record_turn(1.0)
    assert "DAILY_COST_ABOVE_BUDGET" in rules(sent)


def test_old_events_leave_the_window(sent, monkeypatch):
    real = time.time
    monkeypatch.setattr(live_alerts.time, "time", lambda: real() - 3600)
    for _ in range(5):
        live_alerts.record_call("router", "backup")
    sent.clear()
    live_alerts._last_fired.clear()
    monkeypatch.setattr(live_alerts.time, "time", real)
    for _ in range(5):
        live_alerts.record_call("router", "primary")
    assert sent == []
