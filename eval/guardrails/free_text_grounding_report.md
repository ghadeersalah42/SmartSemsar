# Free-text grounding on the trajectory suite (R4.2.4)

- LLM-written replies collected from the R4.1.7 conversations: **100** (33 conversation runs), target 100; 43 fixed fallback replies (no model answered) were left out
- Replies with an ungrounded price / area / compound / date **shown to the client: 0**
- Replies where the model invented a fact and grounding removed it: 4
- Negative control (a made-up fact injected into each reply): **caught 100/100**

| Injected kind | Caught |
|---|---|
| area | 12/12 |
| compound | 36/36 |
| date | 17/17 |
| price | 35/35 |

## Facts the model invented and grounding removed

| Case | Removed |
|---|---|
| H02_contradiction | number 5e+06 |
| H02_contradiction | number 5e+06 |
| H02_contradiction | number 5e+06 |
| H02_contradiction | number 5e+06 |

**PASS**

