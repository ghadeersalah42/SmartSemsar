# Confirm when unsure on the real calls (R4.2.6)

Two layers protect the search from misheard words in a call:

1. **Sara's correction list** (`backend/services/asr_corrections.py`, from the speech branch) fixes known Whisper mishearings before extraction ("بلا"→فيلا, "تمليئك"→تمليك, "التجامعة"→التجمع ...). It is now used in the app's call path and for chat voice notes, not only in the evaluation.
2. **The read-back** (`backend/guardrails/confirm_fields.py`): if anything is still doubtful, the bot reads the key fields back to the client before searching.

Run A is the app as it is now (both layers). Run B is the same calls without the correction list, to show layer 2 on its own: it catches both calls.

# Run A: the app now (corrections + read-back)

### smartsemsar_rec5

- ASR confidence: **0.85** (reads back below 0.65)
- Extraction support (numbers found in the call's words): **1.00** (reads back below 1.0)
- Doubts about the words / fields: none
- **Reads back before searching: no**

| Field | Extracted | Reviewed transcript | Right |
|---|---|---|---|
| property_type | villa | villa | yes |
| deal_type | buy | buy | yes |
| location | التجمع | التجمع | yes |
| bedrooms | 5 | 5 | yes |
| area_sqm | 180.0 | 180 | yes |
| budget_max | 12000000.0 | 12000000 | yes |

<details><summary>Transcript</summary>

```
SPEAKER_00: نحن خير يا فندم مع حضرتك مكتب عقارات لو حضرتك بتدوري علي فيلا تمليك في التجمع خمس غرف ومساحتها حوالي 180 متر ممكن اعرف ميزانيتك محدود كم تقريبا عشان ازبطلك اختيارات مناسبة 12 مليون تمام يا فندم فيلا خمس غرف حوالي 180 متر في التجمع بميزانية 12 مليون هاشوفلك شوية اختيارات مناسبة ممكن احددلك المعادل زيارة او ابعتلك التفاصيل علي الواتساب
```
</details>

### smartsemsar_rec9

- ASR confidence: **0.77** (reads back below 0.65)
- Extraction support (numbers found in the call's words): **1.00** (reads back below 1.0)
- Doubts about the words / fields: none
- **Reads back before searching: no**

| Field | Extracted | Reviewed transcript | Right |
|---|---|---|---|
| property_type | apartment | apartment | yes |
| deal_type | buy | buy | yes |
| location | 6 أكتوبر | أكتوبر | yes |
| bedrooms | 3 | 3 | yes |
| budget_max | 5000000.0 | 5000000 | yes |

<details><summary>Transcript</summary>

```
SPEAKER_00: تحتاج المساعدة بالضبط في العطارات
SPEAKER_01: او انا محتاجة شقة في 6 اكتوبر
SPEAKER_00: تمام شقة في 6 اكتوبر تمليك صح؟ او كم غرفة تقريبا والميزانية؟
SPEAKER_01: اي تلات غرف
SPEAKER_00: تلات غرف حلو والميزانية؟
SPEAKER_01: خمسة مليون جنيه
SPEAKER_00: حوالي خمسة مليون جنيه تمام يا فندم شقة تلات غرف تمليك في اكتوبر حوالي خمسة مليون جنيه شكرا لاتصال حضرتك
```
</details>

**PASS**: every call with a wrong field was read back to the client


# Run B: without the correction list (read-back only)

### smartsemsar_rec5

- ASR confidence: **0.85** (reads back below 0.65)
- Extraction support (numbers found in the call's words): **1.00** (reads back below 1.0)
- Doubts about the words / fields: deal_type: rent, but the call only says buy; property_type unknown in a voice call; budget_max unclear (out_of_range:12,000,000)
- **Reads back before searching: yes**

| Field | Extracted | Reviewed transcript | Right |
|---|---|---|---|
| property_type | unknown | villa | **no** |
| deal_type | rent | buy | **no** |
| location | التجمع | التجمع | yes |
| bedrooms | 5 | 5 | yes |
| area_sqm | 180.0 | 180 | yes |
| budget_max | None | 12000000 | **no** |

What the bot says before searching:

> خليني أتأكد إني فهمتك صح 🙏 عقار إيجار في التجمع، 5 غرف، مساحة حوالي 180 متر. صح كده؟ لو فيه حاجة غلط قولّي الصح.

Wrong fields (property_type, deal_type, budget_max): the read-back lets the client correct them before the search.

<details><summary>Transcript</summary>

```
SPEAKER_00: نحن خير يا فندم مع حضرتك مكتب عقارات لو حضرتك بتدوري علي بلا تمليك في التجمع خمس غرف ومساحتها حوالي 180 متر ممكن اعرف ميزانيتك محدود كم تقريبا عشان ازبطلك اختيارات مناسبة 12 مليون تمام يا فندم بلا خمس غرف حوالي 180 متر في التجمع بميزانية 12 مليون هاشوفلك شوية اختيارات مناسبة ممكن احددلك المعادل زيارة او ابعتلك التفاصيل علي الواتساب
```
</details>

### smartsemsar_rec9

- ASR confidence: **0.77** (reads back below 0.65)
- Extraction support (numbers found in the call's words): **1.00** (reads back below 1.0)
- Doubts about the words / fields: deal_type unknown in a voice call
- **Reads back before searching: yes**

| Field | Extracted | Reviewed transcript | Right |
|---|---|---|---|
| property_type | apartment | apartment | yes |
| deal_type | unknown | buy | **no** |
| location | 6 أكتوبر | أكتوبر | yes |
| bedrooms | 3 | 3 | yes |
| budget_max | 5000000.0 | 5000000 | yes |

What the bot says before searching:

> خليني أتأكد إني فهمتك صح 🙏 شقة في 6 أكتوبر، 3 غرف، ميزانية لحد 5,000,000 جنيه. وعايزه إيجار ولا تمليك؟ صح كده؟ لو فيه حاجة غلط قولّي الصح.

Wrong fields (deal_type): the read-back lets the client correct them before the search.

<details><summary>Transcript</summary>

```
SPEAKER_00: تحتاج المساعدة بالضبط في العطارات
SPEAKER_01: او انا محتاجة شقة في 6 اكتوبر
SPEAKER_00: تمام شقة في 6 اكتوبر تمليئك صح؟ او كم غرفة تقريبا والميزانية؟
SPEAKER_01: اي تلات غرف
SPEAKER_00: تلات غرف حلو والميزانية؟
SPEAKER_01: خمسة مليون جنيه
SPEAKER_00: حوالي خمسة مليون جنيه تمام يا فندم شقة تلات غرف تمليئ في اكتوبر حوالي خمسة مليون جنيه شكرا لاتصال حضرتك
```
</details>

**PASS**: every call with a wrong field was read back to the client


### Note: the first run missed both calls
The first run on these recordings read neither call back, although both had wrong fields:
- **rec5:** Whisper heard "فيلا" as "بلا", the extraction chose "rent" although the call says "تمليك", and the 12 million budget was dropped as out of range for rent.
- **rec9:** Whisper heard "تمليك" as "تمليئك", so the deal type was lost.

The overall ASR confidence was high (0.85 / 0.77) because only one or two words were wrong, and the extraction check looked at numbers only.
The check was widened in `confirm_fields.field_doubts`. A read-back now also happens when:
- the deal type contradicts the call's own words;
- a key field (deal / property type) is unknown in a voice call;
- a value was marked unclear.

It is general, not tied to these words. The result above is after that change.
