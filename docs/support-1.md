# `support/1`: "can you run this model?"

Every code connected to spin_suite answers one question per model file: for each of the six tasks, can it do it,
with which engine, at what cost, and if not, why not. The answer is one JSON document, the same for every code.
The schema is `spin_suite/schemas/support-1.json`; `spin_suite.support.read` checks an answer against it and refuses
a malformed one, naming every violation.

```json
{"schema": "support/1", "code": "QED_Spin", "version": "0.7.1", "commit": "01b99252",
 "model_hash": "<spin_model hash>", "spin_model_version": "1.0.0",
 "tasks": {
   "ground_state":   {"can": true,  "engine": "eigs", "cost": {"core_hours": 0.2, "memory_gb": 3.1}, "reasons": []},
   "thermodynamics": {"can": true,  "engine": "ftlm", "cost": null, "reasons": []},
   "quench":         {"can": false, "engine": null,   "cost": null, "reasons": ["no real-time evolution in this code"]},
   "...": "all six tasks"}}
```

| field | meaning |
|---|---|
| `schema` | `"support/1"` |
| `code`, `version`, `commit` | which code answered, and the exact commit the answer comes from |
| `model_hash` | the `spin_model` hash of the model answered (SHA-256 of its canonical explicit form); `null` only when the code could not read the file (no hash exists), and then every task is refused with the reason. The suite takes such an answer as the code's refusal of this file. |
| `spin_model_version` | the `spin_model` version the code read the file with |
| `tasks` | exactly the six tasks: `ground_state`, `spectrum`, `thermodynamics`, `dynamics`, `quench`, `classical_order` |
| `tasks.<t>.can` | true or false |
| `tasks.<t>.engine` | the engine that would run it (a string when `can` is true) |
| `tasks.<t>.cost` | null when the code has no estimate; else `{"core_hours", "memory_gb"}` for the model's own cluster |
| `tasks.<t>.reasons` | one plain sentence per obstacle, naming the offending term, spin length or size; empty when `can` is true, at least one when false |
| `tasks.<t>.approximation` | optional: what a "can" gives up (e.g. "classical limit", "fixed-node upper bound"); absent means exact, or controlled by a parameter the result records |

Optional extensions (version 1 may grow optional fields, never lose or change these):
- `answered_by`: `"native"`, or the adapter that translated the code's own answer;
- `tasks.<t>.engines`: each engine's own verdict, `{"<engine>": {"can": bool, "reason": "..."}}`, verbatim as the
  code gives it. An adapter keeps them all, so that no reason is lost when another engine can.

Rules:
- The answer comes from the same code path as the code's run-time refusal, so the two cannot disagree.
- A code never drops a term silently: anything it cannot treat is a "cannot" with the reason.
- The planner sets aside, and says so, an answer that breaks the schema or carries another model's hash.
- A code that does not answer yet is shown as "not answering": neither can nor cannot.
