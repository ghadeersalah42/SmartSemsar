"""R4.1.6 backup path: when Groq is down, extraction falls back to Gemini. Newer langchain-google-genai returns the reply
as a list of parts ([{"type": "text", "text": "{...}"}]); it must still be parsed (it used to come back empty)."""
import json
import sys
import types

from backend.services import user_input_text as uit


def test_gemini_list_content_is_parsed(monkeypatch):
    answer = {"location": "التجمع الخامس", "budget_max": 40000, "bedrooms": 3, "property_type": "apartment",
              "deal_type": "rent"}

    class FakeGemini:
        def __init__(self, **kwargs):
            pass

        def invoke(self, msgs):
            return types.SimpleNamespace(content=[{"type": "text", "text": json.dumps(answer, ensure_ascii=False),
                                                   "extras": {"signature": "x"}}])

    monkeypatch.setitem(sys.modules, "langchain_google_genai",
                        types.SimpleNamespace(ChatGoogleGenerativeAI=FakeGemini))
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(uit.ollama, "chat", lambda **k: (_ for _ in ()).throw(RuntimeError("ollama down")))
    req = uit.extract_requirements(raw_text="عايز شقة 3 أوض في التجمع الخامس إيجار بحدود 40 ألف")
    assert req.bedrooms == 3 and req.budget_max == 40000 and req.deal_type == "rent"


def test_backup_model_is_not_the_removed_one():
    from backend.ai_config import model_default
    assert model_default("intake_backup") != "gemini-2.5-flash"     # 404 on Google since late 2026
