# What leaves Smart Semsar: data sent to outside services (R4.3.6)

Rule: personal data (client name, phone, email) is masked before it leaves, unless the task cannot be done without it.
Masking is `backend/guardrails/pii.py` (`mask_pii`): Egyptian mobiles and landlines (Latin or Arabic digits, with or
without +20), emails, names after "اسمي / معاك / my name is / esmy", and every name typed into the booking form.

| Service | What it receives | Fields | Personal data | Where in the code |
|---|---|---|---|---|
| **Groq**: input guard (gpt-oss-20b) | the client's message + up to 3 earlier messages | text | **masked** (R4.3.6) | `backend/guardrails/input_guard.py` `_user_content` |
| **Groq**: requirement extraction (gpt-oss-120b) | the client's text and/or the call transcript | text, transcript in `<untrusted_data>` | **masked** (R4.3.6); instruction-like sentences removed (R4.3.3) | `backend/services/user_input_text.py` `build_user_prompt` |
| **Groq**: intent + orchestrator (gpt-oss-20b) | the client's message inside the routing / intent prompt | text | **phones and emails masked** (R4.3.6, `structured_llm.invoke` + `pii.mask_contacts`); names stay because the orchestrator's reply may greet the client by name | `backend/agents/intent_detector.py`, `backend/agents/routing_node.py` via `structured_llm` |
| **Groq**: Whisper (whisper-large-v3) | the client's voice note | audio | **not masked**: audio can't be masked before speech-to-text. Only voice notes the client records in the chat | `backend/services/user_input_text.py` `transcribe_voice_note_scored` |
| **Gemini**: backup for extraction / routing (R4.1.6) | same as the Groq call it replaces | text | same as the Groq row it replaces | `user_input_text._llm_json`, `structured_llm._call_gemini` |
| **Gemini**: call extraction (pipeline) | the call transcript | transcript in `<untrusted_data>` | **masked** (R4.3.6) | `backend/services/pipeline.py`, `backend/services/user_input_audio.py` `extract_customer_profile` |
| **Gemini / Groq vision**: furniture photos | the photo of a piece of furniture | image | none expected (furniture photos); the text it reads back is screened (R4.3.3) | `backend/services/vision_service.py`, `backend/schema/design.py` |
| **Gemini / Groq**: furniture plan | listing layout, catalog, the client's style choices | JSON | none | `backend/services/llm_furnisher.py` |
| **Colab (Hunyuan3D)**: photo to 3D | the furniture photo | image | none expected | `backend/services/colab_service.py` |
| **LangSmith**: traces | every LangChain / LangGraph step: inputs, outputs, metadata | JSON | **masked** by the anonymizer on every trace (names, phones, emails, and keys such as `customer_name`, `customer_phone`) | `backend/guardrails/pii.py` `install_langsmith_masking`, `langsmith_ops/tracer.py` |
| **Telegram**: property report | the report sent to **the client's own** Telegram chat | property, price, installment estimate, the client's name, the booking date/time | **not masked, needed**: the client is the receiver, and the chat id comes from the verified `/start` link | `smart_semsar_ui/services/telegram_service.py` `send_property_report` |
| **Google Calendar**: viewing booking | an event in the agency calendar | property, date/time, client name and phone (description + private properties) | **not masked, needed**: the agent has to call the client to confirm the viewing; only after an explicit yes (R4.1.5) | `backend/services/google_calendar_service.py` `create_viewing_event` |

Notes
1. **Intent / orchestrator:** phones and emails are masked; the client's name is kept on purpose, because the router
   writes the reply and may greet the client by name. Masking the name would make the reply say `[NAME]`.
2. The client's own data in their own Telegram report, and the booking in the agency calendar, are the task itself.
3. The calendar *read* tool (`get_upcoming_events`, other clients' names and phones) is in no chat node's allowlist
   (R4.3.2, `eval/security/isolation_report.md`).

Evidence: `eval/security/service_traces_report.md` (`run_service_traces.py`): a real chat turn on Groq and a real call
extraction on Gemini, both traced in LangSmith (project `smart-semsar`), read back from LangSmith: 0 raw phone numbers,
emails or names in 17 traced runs. The Telegram report and the Calendar event are built and shown, not sent.
`tests/test_ai_security_data_out_3_6.py` checks the masking rows without keys.
