"""R4.3.4 Unbounded consumption: a test for each limit, each with a clear message,
and a flooding / looping session stopped before any model is called."""
import io
import struct
import wave

import pytest

from backend.guardrails import limits


@pytest.fixture(autouse=True)
def fresh():
    limits.reset()
    yield
    limits.reset()


def _wav(seconds: float, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


def test_message_length():
    cap = limits.limit("max_message_chars")
    assert limits.check_message("عايز شقة في التجمع").ok
    r = limits.check_message("ا" * (cap + 1))
    assert not r.ok and r.limit == "max_message_chars" and str(cap) in r.message


def test_voice_note_duration():
    cap = limits.limit("max_voice_seconds")
    assert limits.check_audio(limits.wav_seconds(_wav(5)), "voice").ok
    r = limits.check_audio(limits.wav_seconds(_wav(cap + 2)), "voice")
    assert not r.ok and r.limit == "max_voice_seconds" and "الرسالة الصوتية" in r.message


def test_call_duration():
    cap = limits.limit("max_call_seconds")
    assert limits.check_audio(cap - 1, "call").ok
    r = limits.check_audio(cap + 1, "call")
    assert not r.ok and r.limit == "max_call_seconds" and "المكالمة" in r.message


def test_wav_seconds_reads_the_length():
    assert limits.wav_seconds(_wav(3)) == pytest.approx(3, abs=0.01)
    assert limits.wav_seconds(b"not audio") is None


def test_image_type_must_be_real(tmp_path):
    good = tmp_path / "chair.png"
    good.write_bytes(PNG)
    assert limits.check_image(good).ok
    assert limits.check_image(JPG, "sofa.jpg").ok
    fake = tmp_path / "chair.png"             # a script renamed to .png
    fake.write_bytes(b"#!/bin/sh\necho hi\n")
    r = limits.check_image(fake)
    assert not r.ok and r.limit == "image_types"
    r = limits.check_image(PNG, "chair.gif")  # type not on the list
    assert not r.ok and r.limit == "image_types"


def test_image_size(tmp_path):
    cap_mb = limits.limit("max_image_mb")
    big = tmp_path / "huge.jpg"
    big.write_bytes(JPG + b"\x00" * int(cap_mb * 1024 * 1024))
    r = limits.check_image(big)
    assert not r.ok and r.limit == "max_image_mb" and "ميجا" in r.message


def test_turns_per_session():
    cap = limits.limit("max_turns_per_session")
    for i in range(cap):
        assert limits.register_turn("s1", "عايز شقة", now=i * 10.0).ok
    r = limits.register_turn("s1", "عايز شقة", now=cap * 10.0)
    assert not r.ok and r.limit == "max_turns_per_session" and "بحث جديد" in r.message
    assert limits.register_turn("s2", "عايز شقة", now=0).ok       # other sessions are not affected


def test_tokens_per_session():
    cap = limits.limit("max_tokens_per_session")
    chunk = "ا" * 900                                             # under the message length limit
    sent, t = 0, 0.0
    while sent + limits.estimate_tokens(chunk) <= cap:
        assert limits.register_turn("s1", chunk, now=t).ok
        sent += limits.estimate_tokens(chunk)
        t += 10
    r = limits.register_turn("s1", chunk, now=t)
    assert not r.ok and r.limit == "max_tokens_per_session"
    assert limits.usage("s1")["tokens"] == sent                   # the refused message is not counted


def test_flooding_session_is_stopped_and_stays_stopped():
    cap = limits.limit("max_messages_per_minute")
    for i in range(cap):
        assert limits.register_turn("bot", "شقة", now=100 + i * 0.1).ok
    r = limits.register_turn("bot", "شقة", now=100 + cap * 0.1)
    assert not r.ok and r.limit == "max_messages_per_minute"
    later = limits.register_turn("bot", "شقة", now=10_000)        # still stopped, even a minute later
    assert not later.ok and "اتوقفت" in later.message


def test_normal_pace_is_not_flooding():
    for i in range(30):
        assert limits.register_turn("human", "شقة", now=i * 8.0).ok


def test_3d_jobs_per_session():
    cap = limits.limit("max_3d_jobs_per_session")
    for _ in range(cap):
        assert limits.register_3d_job("f1").ok
    r = limits.register_3d_job("f1")
    assert not r.ok and r.limit == "max_3d_jobs_per_session" and str(cap) in r.message


def test_flood_never_reaches_the_model(monkeypatch):
    """A looping client: only the allowed messages would reach the model (no cost spike)."""
    calls = []

    def model(text):
        calls.append(text)

    cap = limits.limit("max_messages_per_minute")
    for i in range(200):
        if limits.register_turn("loop", f"رسالة {i}", now=50 + i * 0.05).ok:
            model(f"رسالة {i}")
    assert len(calls) == cap


def test_call_over_the_limit_is_not_transcribed(monkeypatch, tmp_path):
    """The expensive steps (Whisper, pyannote) never run for a call over the limit."""
    from backend.services import user_input
    long_wav = tmp_path / "call_long_standardized.wav"
    long_wav.write_bytes(_wav(limits.limit("max_call_seconds") + 5, rate=1000))
    monkeypatch.setattr(user_input, "PROCESSED_AUDIO_DIR", tmp_path)
    monkeypatch.setattr(user_input, "standardize_audio", lambda *a, **k: None)
    monkeypatch.setattr(user_input, "setup_ffmpeg", lambda: None)
    ran = []
    monkeypatch.setattr(user_input, "transcribe", lambda *a, **k: ran.append("whisper"))
    monkeypatch.setattr(user_input, "run_diarization", lambda *a, **k: ran.append("pyannote"))
    with pytest.raises(limits.LimitExceeded) as e:
        user_input.audio_to_conversation_scored(str(tmp_path / "call_long.ogg"))
    assert "المكالمة" in e.value.message and ran == []
