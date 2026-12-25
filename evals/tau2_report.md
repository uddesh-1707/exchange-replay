# tau2-bench retail test split: Exchange Replay score

**Result: on this model, the gated agent scored below the stock tau2 agent at every pass^k.** At pass^1 the gate reached 0.594 against stock's 0.662. The gap widens with repeats: at pass^4 the gate reached 0.200 against stock's 0.425.

This is a custom tau2 score, not a leaderboard result. The gated agent runs inside tau2's simulator and evaluator, and the simulated customer and the judge use the same model.

## Setup

- Model: `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b`, served through NVIDIA's free build.nvidia.com catalog. The same model plays all three roles: agent, simulated customer and judge.
- Benchmark: 40 tasks from the tau2-bench retail test split, at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`. SHA-256 of `tasks.json` `8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8`, `db.json` `413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765`, `split_tasks.json` `ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20`, `policy.md` `2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467`.
- Trials: 4 per task for the full run, 160 trials per agent. 32 of the 40 tasks are outside the original eight-case development set; the other 8 were inspected while the gated agent was built.
- Cost: $0.00. The free catalog's prices are $0.0 per million input and output tokens, and the run used 5,967 model calls. This is an estimate from token counts, not a figure read from a bill, so reconcile it with the provider's bill before treating it as actual cost.
- Rate: 38 requests per minute for the whole account, shared by 8 parallel workers. The average was 10.98 per minute, and the busiest minute had 11 calls.
- Versions: Python 3.13.5, litellm 1.82.6, exchange-replay 0.1.0.
- The full run was resumed from a saved state file. Its final invocation made 11 calls; the other calls came from earlier invocations.

## Full run: gated agent against stock (40 tasks, 4 trials)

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
python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --free-tier --rpm 38 --workers 4 \
  --agent-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --user-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b \
  --judge-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --state-file run.json --report report.md
```

The key goes in `NVIDIA_NIM_API_KEY`. The command needs the optional `tau2` extra; see the README.
