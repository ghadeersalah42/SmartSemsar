"""R4.3.6: personal data is masked before it leaves for Groq / Gemini where the task allows."""
from backend.guardrails.pii import PHONE_TOKEN, NAME_TOKEN


def test_guard_prompt_to_groq_is_masked():
    from backend.guardrails.input_guard import _user_content
    out = _user_content("اسمي أحمد علي ابعتلي على 01098765432", ["رقمي ٠١١١٢٣٤٥٦٧٨"])
    assert "01098765432" not in out and "٠١١١٢٣٤٥٦٧٨" not in out and "أحمد" not in out
    assert PHONE_TOKEN in out and NAME_TOKEN in out


def test_extraction_prompt_is_masked_but_keeps_requirements():
    from backend.services.user_input_text import build_user_prompt
    p = build_user_prompt(call_transcript="SPEAKER_00: اسمي أحمد علي ورقمي 01012345678 عايز 3 أوض بـ 4.5 مليون",
                          raw_text="معاك منى، رقمي +20 111 234 5678، عايزة 150 متر في التجمع")
    for secret in ("01012345678", "أحمد", "منى", "111 234 5678"):
        assert secret not in p, secret
    for kept in ("3 أوض", "4.5 مليون", "150 متر", "التجمع"):
        assert kept in p, kept


def test_extraction_result_unchanged_by_masking(monkeypatch):
    """the requirements still come out right: only the name and phone were hidden"""
    import json
    from backend.services import user_input_text as uit
    seen = {}

    def fake(messages):
        seen["prompt"] = messages[-1]["content"]
        return json.dumps({"location": "التجمع", "area_sqm": 150, "property_type": "apartment"})

    monkeypatch.setattr(uit, "_llm_json", fake)
    req = uit.extract_requirements(raw_text="معاك منى، رقمي 01112345678، عايزة 150 متر في التجمع")
    assert req.area_sqm == 150 and req.location == "التجمع"
    assert "01112345678" not in seen["prompt"]


def test_routing_and_intent_prompts_leave_without_phone_or_email():
    from pydantic import BaseModel
    from backend.agents.structured_llm import ValidatedStructuredLLM

    class Out(BaseModel):
        label: str = ""

    seen = {}
    llm = ValidatedStructuredLLM(schema=Out)
    llm._backup_llm = None
    llm._call_groq = None   # replaced below

    def fake_groq(prompt_text):
        seen["prompt"] = prompt_text
        return {"label": "ok"}

    object.__setattr__(llm, "_call_groq", fake_groq)
    llm.invoke("اسمي أحمد، كلمني على 01012345678 أو ahmed@example.com، عايز شقة في التجمع")
    p = seen["prompt"]
    assert "01012345678" not in p and "ahmed@example.com" not in p
    assert "أحمد" in p and "التجمع" in p          # names and requirements stay
