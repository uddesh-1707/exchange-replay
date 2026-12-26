# Debugging with traces

Status: one failure found and fixed from live runs on case 0.

This page records real failures or slow steps found by running the live model driver on the training case (case 0) only, never a held-out case. Each entry gives the symptom, what the trace showed, the root cause, the fix, and the result after the fix. The second live run was a diagnostic rerun, so the queue timeline picture was not captured; the evidence is the span attributes and the raw provider replies.

## How to read a trace now

Open a case in the supervisor queue and look at the Trace Timeline above the audit history. Each row is one span:

| Row label | Spans shown |
| --- | --- |
| Reasoning step | `model.call`, one per model turn |
| Tool call | `mcp.*` read tools |
| Guard check | `agent.prepare_proposal`, `server.commit_exchange`, `api.commit_exchange` |
| Approval | the other `api.*` decision spans |
| Agent phase | any other agent step, such as `agent.gather_facts` |

Bars share one scale, so equal durations draw equal bars. The "slowest step" flag goes to the longest row that has no child rows, so a row that has child rows, such as `agent.gather_facts` once it has opened a tool call, is never eligible. A gather phase that stops at the tool budget before opening a child span has no children and can carry the flag. A failed or blocked step is shaded with its reason when one was recorded, for example a stale proposal version or a changed stock count; a span that ended in an error with no recorded reason shows only a generic "error" flag.

To see the same spans in Phoenix, follow the Trace debugging steps in the README. Phoenix only receives spans created after the app starts with the endpoint set; spans already stored (in SQLite, or in Postgres when `EXCHANGE_REPLAY_DATABASE_URL` is set) are not sent to it later.

## Entries

### 1. Reasoning spent the whole output cap, so a valid run looked like a refusal

- Symptom: on case 0 the live agent made five valid reads, then handed off with "Policy requires manual review", and the sixth `model.call` span carried `guard.outcome = no_tool_call`.
- What the trace showed: the sixth call reported 1,024 output tokens and the provider's finish reason was `length`, with empty content and no tool call. All 1,024 tokens were reasoning tokens. The earlier five calls used between 65 and 195 tokens each.
- Root cause: the free model reasons before it calls a tool, and that reasoning counts against `OUTPUT_TOKEN_CAP`. Once the order and two catalog results were in the prompt, the reasoning grew past 1,024 tokens and the reply was cut off before any tool call. The driver reads an empty tool-call list as `no_tool_call` and hands off, so a truncated reply was reported as a policy handoff.
- Fix: `OUTPUT_TOKEN_CAP` in `src/exchange_replay/nvidia.py` is now 4096.
- After the fix: the same case ran seven model calls with no guard outcomes; the model made a sixth read (`get_variant_availability`) and then chose `request_handoff` itself. Calls five and six used 3,898 and 2,643 output tokens, so the old cap would not have been enough there either.
- Still open: truncation and a deliberate no-call reply share one outcome label, and a 4096 cap raises the worst-case tokens per run. Neither is changed here.
