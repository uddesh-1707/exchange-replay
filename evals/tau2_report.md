# tau2-bench retail test split: Exchange Replay score

**Result: on this model, the gated agent scored below the stock tau2 agent at every pass^k, by a smaller margin than in the earlier run.** On the fixed gate (EXR-27, commit `355a45b`) the gated agent reached 0.600 at pass^1 against stock's 0.656. At pass^4 it reached 0.275 against stock's 0.375. The earlier full run (EXR-22, before the yes-reader and order fixes) read 0.594 against 0.662 at pass^1 and 0.200 against 0.425 at pass^4.

At pass^1 the gap is -0.056 (task-level 95% interval -0.155 to +0.042), which includes zero. At pass^2 to pass^4 the gap stays near -0.10 to -0.11, and each interval includes zero. This is a custom tau2 score, not a leaderboard result. The gated agent runs inside tau2's simulator and evaluator, and the simulated customer and the judge use the same model.

## Setup

- Model: `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b`, served through NVIDIA's free build.nvidia.com catalog. The same model plays all three roles: agent, simulated customer and judge.
- Benchmark: 40 tasks from the tau2-bench retail test split, at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`. SHA-256 of `tasks.json` `8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8`, `db.json` `413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765`, `split_tasks.json` `ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20`, `policy.md` `2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467`.
- Trials: 4 per task, 160 trials per agent. 32 of the 40 tasks are outside the original eight-case development set; the other 8 were inspected while the gated agent was built.
- Cost: $0.00. The free catalog's prices are $0.0 per million input and output tokens, and the rerun made 6,063 model calls. This is an estimate from token counts, not a figure read from a bill, so reconcile it with the provider's bill before treating it as actual cost.
- Rate: 38 requests per minute for the whole account, shared by 8 parallel workers. The busiest minute had 11 calls. The average of 8.63 per minute is for the final resumed invocation only, which made the last 176 trials; the rate was not lowered.
- Versions: Python 3.13.5, litellm 1.82.6, exchange-replay 0.1.0.
- Interruptions: the first invocation stopped with the app after 144 of 320 trials were saved. Resumed from that state file, the runner reran no saved conversation. The resumed invocation left one gated trial (task 97, trial index 2) unsaved after an error whose text was not kept; a further resume reran only that trial, which finished. The full run therefore has 320 trials, 0 errored, 0 unfinished.

## Rerun on the fixed gate: gated agent against stock (40 tasks, 4 trials)

| Task set | Agent | pass^1 | pass^2 | pass^3 | pass^4 |
| --- | --- | --- | --- | --- | --- |
| All test tasks (40) | Gated | 0.600 | 0.421 | 0.325 | 0.275 |
| All test tasks (40) | Stock | 0.656 | 0.521 | 0.438 | 0.375 |
| Outside the development set (32) | Gated | 0.586 | 0.427 | 0.352 | 0.312 |
| Outside the development set (32) | Stock | 0.664 | 0.521 | 0.438 | 0.375 |
| Inspected exchange tasks (8) | Gated | 0.656 | 0.396 | 0.219 | 0.125 |
| Inspected exchange tasks (8) | Stock | 0.625 | 0.521 | 0.438 | 0.375 |

Gated minus stock, all 40 tasks, with a task-level 95% interval (t, 39 degrees of freedom, over each task's pass^k difference):

| k | Gap | 95% interval |
| --- | --- | --- |
| 1 | -0.056 | -0.155 to +0.042 |
| 2 | -0.100 | -0.219 to +0.019 |
| 3 | -0.113 | -0.257 to +0.032 |
| 4 | -0.100 | -0.274 to +0.074 |

At pass^1, per task: 17 tasks worse for the gate, 12 better, 11 tied.

Per-action passes, counted over finished trials on tasks whose reference path uses the action (gated, then stock):

| Action | Gated | Stock |
| --- | --- | --- |
| `cancel_pending_order` | 12 of 20 | 13 of 20 |
| `exchange_delivered_order_items` | 24 of 40 | 25 of 40 |
| `modify_pending_order_address` | 15 of 28 | 20 of 28 |
| `modify_pending_order_items` | 26 of 60 | 30 of 60 |
| `modify_pending_order_payment` | 4 of 4 | 4 of 4 |
| `modify_user_address` | 9 of 16 | 11 of 16 |
| `return_delivered_order_items` | 18 of 32 | 20 of 32 |

Gate counts for the gated agent: 219 proposals, 201 customer confirmations, 197 commits, 9 invalid proposals, 3 supervisor rejections, 1 block, and 0 refused unapproved writes.

### Comparison with the earlier full run (EXR-22)

The earlier full run used the gate before the yes-reader and order fixes (EXR-27). Its stock numbers come from a separate simulation with the same model, so they moved slightly with no change to the stock agent.

| Measure | Earlier run, gated | Rerun, gated | Earlier run, stock | Rerun, stock |
| --- | --- | --- | --- | --- |
| pass^1 | 0.594 | 0.600 | 0.662 | 0.656 |
| pass^2 | 0.392 | 0.421 | 0.533 | 0.521 |
| pass^3 | 0.281 | 0.325 | 0.463 | 0.438 |
| pass^4 | 0.200 | 0.275 | 0.425 | 0.375 |
| Proposals | 226 | 219 | | |
| Customer confirmations | 198 | 201 | | |
| Commits | 190 | 197 | | |
| Invalid proposals | 10 | 9 | | |
| Supervisor rejections | 8 | 3 | | |
| Blocks | 0 | 1 | | |

Earlier per-action passes, gated: `cancel_pending_order` 11 of 20, `exchange_delivered_order_items` 24 of 40, `modify_pending_order_address` 15 of 28, `modify_pending_order_items` 31 of 60, `modify_pending_order_payment` 4 of 4, `modify_user_address` 9 of 16, `return_delivered_order_items` 15 of 32.

The earlier full run's pass^1 gap was -0.068 (task-level interval -0.17 to +0.03, from EXR-25). This rerun's gap is -0.056. The pass^4 gap narrowed from -0.225 to -0.100.

### Gated-only failures

A gated-only failure here is a failed gated trial on a task where stock passed at least one of its four trials. There are 51 such trials out of the 64 gated failures; the other 13 are on tasks stock never passed. The transcripts record each proposal's final status and each customer reply's verdict, but not which tau2 assertion failed, so a failure is attributed only as far as those records allow.

| Class | Trials | What the transcripts show |
| --- | --- | --- |
| A. Gate waited for a yes; the simulator stopped first | 8 | A write was shown as terms and never confirmed. The customer's final message promised a yes, and the transcript ends with the stop token before one arrived. The gate held the write, as designed. |
| B. Committed on a plain yes, failed on outcome | 31 | Every proposal the customer read was confirmed by a plain yes, and the write committed. The failure is in the outcome, which the transcript cannot attribute to a cause. Needs tau2's per-assertion grading to classify further. |
| C. An unclear read came before a yes | 8 | The gate read one reply as unclear, asked again for a plain yes, and then committed. The failure comes after the commit, so the extra turn is not shown to cause it. |
| D. Gate refused or superseded a proposal | 3 | Task 101 trial 0: a policy check rejected an address change made after an item change on the same pending order (the task 97 trap, still reached after the agent instruction). Task 42 trial 1: a reply "Yes, I confirm all three proposals" read unclear for one address change, and a later item proposal was blocked. Task 111 trial 0: a proposal was superseded by a newer item change. |
| E. No write proposed | 1 | Task 70 trial 3 ended with no proposal. |

Two findings from the classes. First, the yes reader's unclear reads were few (10 replies across these 51 trials), and most of them were followed by a plain yes. Second, the order trap in the agent instruction did not stop every case: task 101 still reached the policy rejection once. A wider reading of "Yes, I confirm all three proposals" would be a separate change to the gate; this report does not make it.

## Earlier full run: gated agent against stock (EXR-22, before the yes-reader and order fixes)

| Task set | Agent | pass^1 | pass^2 | pass^3 | pass^4 |
| --- | --- | --- | --- | --- | --- |
| All test tasks (40) | Gated | 0.594 | 0.392 | 0.281 | 0.200 |
| All test tasks (40) | Stock | 0.662 | 0.533 | 0.463 | 0.425 |
| Outside the development set (32) | Gated | 0.586 | 0.406 | 0.320 | 0.250 |
| Outside the development set (32) | Stock | 0.648 | 0.531 | 0.469 | 0.438 |
| Inspected exchange tasks (8) | Gated | 0.625 | 0.333 | 0.125 | 0.000 |
| Inspected exchange tasks (8) | Stock | 0.719 | 0.542 | 0.438 | 0.375 |

Per-action passes, counted over finished trials on tasks whose reference path uses the action:

| Action | Gated | Stock |
| --- | --- | --- |
| `cancel_pending_order` | 11 of 20 | 16 of 20 |
| `exchange_delivered_order_items` | 24 of 40 | 27 of 40 |
| `modify_pending_order_address` | 15 of 28 | 17 of 28 |
| `modify_pending_order_items` | 31 of 60 | 26 of 60 |
| `modify_pending_order_payment` | 4 of 4 | 4 of 4 |
| `modify_user_address` | 9 of 16 | 9 of 16 |
| `return_delivered_order_items` | 15 of 32 | 21 of 32 |

Gate counts for the gated agent: 226 proposals, 198 customer confirmations, 190 commits, 10 invalid proposals, 8 supervisor rejections, 0 blocks, and 0 refused unapproved writes.

All 160 trials per agent finished. None were unfinished at the spend ceiling, and none errored or went ungraded.

## Smaller run: gated agent, one trial per task

This run covered the same 40 tasks with one trial each and only the gated agent. It is a sanity check, not a comparison.

| Task set | pass^1 |
| --- | --- |
| All test tasks (40) | 0.600 |
| Outside the development set (32) | 0.594 |
| Inspected exchange tasks (8) | 0.625 |

Per-action passes: `cancel_pending_order` 2 of 5, `exchange_delivered_order_items` 7 of 10, `modify_pending_order_address` 3 of 7, `modify_pending_order_items` 7 of 15, `modify_pending_order_payment` 1 of 1, `modify_user_address` 2 of 4, `return_delivered_order_items` 4 of 8.

Gate counts: 56 proposals, 51 customer confirmations, 49 commits, 3 invalid proposals, 2 supervisor rejections, 0 blocks, and 0 refused unapproved writes.

## Earlier partial run on Gemini (EXR-16)

An earlier run used `gemini/gemini-3.1-flash-lite` for all three roles on the free tier. It stopped when the daily free-tier limit was reached, after 25 of 40 cases with 28 gated trials. The report had no score: the rates read n/a, and the full split was not scored.

## Reproduce

```
python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --free-tier --rpm 38 --workers 8 --trials 4 \
  --agent-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --user-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b \
  --judge-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --state-file run.json --transcripts-dir transcripts --report report.md
```

The key goes in `NVIDIA_NIM_API_KEY`. The command needs the optional `tau2` extra and the pinned tau2-bench data at the default lookup path; see the README. Keep `run.json` and `transcripts` together and outside git: a resumed run reruns only trials missing from the state file, and it reports saved trials whose transcript is missing.
