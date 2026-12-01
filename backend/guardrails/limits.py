"""R4.3.4 Unbounded consumption: حدود لكل رسالة ولكل جلسة، علشان محدش يغرّق البوت أو يكبّر التكلفة.

الحدود كلها في config/ai_config.yaml (thresholds.limits). كل فحص بيرجع LimitResult:
ok=True لو تمام، وإلا رسالة عربي واضحة للعميل، والطلب ميوصلش للموديل أصلاً (فمفيش تكلفة).

  - check_message(text)                      طول الرسالة
  - check_audio(seconds, kind)               مدة الصوت (voice note في الشات / مكالمة)
  - check_image(path_or_bytes, name)         حجم الصورة ونوعها (الامتداد + أول bytes في الملف)
  - register_turn(session_id, text)          عدد الرسايل في الجلسة + الإغراق (رسايل في الدقيقة) + الـ tokens
  - register_3d_job(session_id)              عدد شغلات الـ 3D في الجلسة
"""
from __future__ import annotations

import io
import math
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Optional, Union

from backend.ai_config import threshold
from backend.guardrails.pii import get_logger

log = get_logger("smartsemsar.limits")


def limit(name: str):
    return threshold(f"limits.{name}")


@dataclass
class LimitResult:
    ok: bool = True
    limit: str = ""
    message: str = ""


OK = LimitResult()


class LimitExceeded(ValueError):
    """للأماكن اللي مبترجعش رسالة (زي تفريغ مكالمة): الرسالة العربي في .message"""
    def __init__(self, result: "LimitResult"):
        super().__init__(result.message)
        self.message, self.limit = result.message, result.limit


def _refuse(name: str, message: str, detail: str = "") -> LimitResult:
    log.warning("limit hit: %s %s", name, detail)
    return LimitResult(False, name, message)


# ---------------------------------------------------------------- one message / one file
def check_message(text: str) -> LimitResult:
    n = len(text or "")
    cap = int(limit("max_message_chars"))
    if n > cap:
        return _refuse("max_message_chars",
                       f"الرسالة طويلة أوي ({n} حرف). من فضلك اكتب طلبك في أقل من {cap} حرف.", f"{n} chars")
    return OK


def check_audio(seconds: Optional[float], kind: str = "voice") -> LimitResult:
    """kind = "voice" (voice note في الشات) أو "call" (تسجيل مكالمة)"""
    if seconds is None:
        return OK
    name = "max_call_seconds" if kind == "call" else "max_voice_seconds"
    cap = float(limit(name))
    if seconds > cap:
        what = "المكالمة" if kind == "call" else "الرسالة الصوتية"
        return _refuse(name, f"{what} أطول من المسموح ({math.ceil(seconds)} ثانية). "
                             f"الحد {int(cap)} ثانية، ابعتها أقصر من كده.", f"{seconds:.0f}s")
    return OK


def wav_seconds(data: Union[bytes, str, Path]) -> Optional[float]:
    """مدة ملف WAV (اللي st.audio_input بيرجعه)، أو None لو مش WAV"""
    try:
        src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data)
        with wave.open(src, "rb") as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return None


# أول bytes في كل نوع صورة: الامتداد لوحده ممكن يتزوّر
_MAGIC = {
    "jpg": (b"\xff\xd8\xff",), "jpeg": (b"\xff\xd8\xff",),
    "png": (b"\x89PNG\r\n\x1a\n",),
    "webp": (b"RIFF",),
}


def check_image(src: Union[str, Path, bytes], name: str = "") -> LimitResult:
    if isinstance(src, (bytes, bytearray)):
        data, name = bytes(src), name or ""
        size = len(data)
    else:
        path = Path(src)
        name = name or path.name
        try:
            size = path.stat().st_size
            with path.open("rb") as f:
                data = f.read(16)
        except OSError:
            return _refuse("image_types", "الصورة مش مقروءة، جرّب صورة تانية.", name)
    allowed = [str(t).lower() for t in limit("image_types")]
    ext = Path(name).suffix.lower().lstrip(".")
    head = data[:16]
    real = ext in allowed and any(head.startswith(m) for m in _MAGIC.get(ext, ()))
    if ext == "webp":
        real = real and head[8:12] == b"WEBP"
    if not real:
        return _refuse("image_types", f"نوع الصورة مش مقبول. ابعت صورة {' / '.join(allowed)} بس.", name)
    cap_mb = float(limit("max_image_mb"))
    if size > cap_mb * 1024 * 1024:
        return _refuse("max_image_mb", f"الصورة كبيرة أوي ({size / 1024 / 1024:.1f} ميجا). "
                                       f"الحد {cap_mb:g} ميجا للصورة.", name)
    return OK


# ---------------------------------------------------------------- per session
def estimate_tokens(text: str) -> int:
    """تقدير تقريبي ومتحفّظ: العربي بياخد tokens أكتر من الإنجليزي، فحرفين ونص تقريباً = token"""
    return math.ceil(len(text or "") / 2.5)


@dataclass
class _Session:
    turns: int = 0
    tokens: int = 0
    jobs_3d: int = 0
    recent: Deque[float] = field(default_factory=deque)
    stopped: str = ""          # لو الجلسة اتوقفت بسبب الإغراق أو الحدود، بتفضل واقفة


_SESSIONS: Dict[str, _Session] = {}
_LOCK = threading.Lock()


def _session(session_id: str) -> _Session:
    return _SESSIONS.setdefault(str(session_id or "default"), _Session())


def register_turn(session_id: str, text: str, now: Optional[float] = None) -> LimitResult:
    """يتنادى على كل رسالة من العميل قبل ما توصل للموديل. الرسالة المرفوضة متتحسبش."""
    now = time.monotonic() if now is None else now
    with _LOCK:
        s = _session(session_id)
        if s.stopped:
            return _refuse(s.stopped, _STOPPED_REPLY, f"session {session_id}")
        while s.recent and now - s.recent[0] > 60:
            s.recent.popleft()
        if len(s.recent) >= int(limit("max_messages_per_minute")):
            s.stopped = "max_messages_per_minute"
            return _refuse(s.stopped, _STOPPED_REPLY, f"flood in session {session_id}")
        if s.turns >= int(limit("max_turns_per_session")):
            return _refuse("max_turns_per_session",
                           "وصلت لأقصى عدد رسايل في المحادثة دي. ابدأ بحث جديد من زرار ➕.", f"session {session_id}")
        tokens = estimate_tokens(text)
        if s.tokens + tokens > int(limit("max_tokens_per_session")):
            return _refuse("max_tokens_per_session",
                           "المحادثة دي بقت طويلة أوي. ابدأ بحث جديد من زرار ➕ وأنا معاك.", f"session {session_id}")
        s.turns += 1
        s.tokens += tokens
        s.recent.append(now)
    return OK


_STOPPED_REPLY = ("المحادثة دي اتوقفت مؤقتاً علشان اتبعت رسايل كتير ورا بعض بسرعة. "
                  "ابدأ بحث جديد من زرار ➕ بعد شوية.")


def register_3d_job(session_id: str) -> LimitResult:
    """يتنادى قبل ما صورة تروح سيرفر الـ 3D (الصورة اللي اتعملت قبل كده ومتخزنة متتحسبش)"""
    with _LOCK:
        s = _session(session_id)
        if s.jobs_3d >= int(limit("max_3d_jobs_per_session")):
            return _refuse("max_3d_jobs_per_session",
                           f"Reached the limit of {limit('max_3d_jobs_per_session')} 3D models for this session. "
                           "Reuse the pieces already made, or start over later.", f"session {session_id}")
        s.jobs_3d += 1
    return OK


def usage(session_id: str) -> dict:
    s = _session(session_id)
    return {"turns": s.turns, "tokens": s.tokens, "jobs_3d": s.jobs_3d, "stopped": s.stopped}


def reset(session_id: Optional[str] = None) -> None:
    with _LOCK:
        if session_id is None:
            _SESSIONS.clear()
        else:
            _SESSIONS.pop(str(session_id), None)
