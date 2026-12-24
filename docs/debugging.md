# Debugging with traces

Status: waiting on live runs. No failure or bottleneck below has been found yet, and none is claimed.

This page will record two or three real failures or slow steps found by running the live model driver on the training case (case 0) only, never a held-out case. Each entry will give the symptom, the trace picture from the queue timeline, the root cause, the fix, and the trace after the fix.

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

To see the same spans in Phoenix, follow the Trace debugging steps in the README. Phoenix only receives spans created after the app starts with the endpoint set; spans already stored in SQLite are not sent to it later.

## Entries

None yet.
