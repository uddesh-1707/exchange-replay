# tau2-bench retail test split: Exchange Replay score

**Incomplete run: no score.** An agent is missing or has a task without enough finished trials (provider, judge or budget failures do not count as finished); its rates read n/a.

This is a custom tau2 score, not a leaderboard result: the gated agent runs inside tau2's simulator and evaluator, and the simulated customer and the judge use the models listed below.

- Benchmark: tau2-bench retail test split (40 tasks) at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`; SHA-256 of `tasks.json` `8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8`, `db.json` `413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765`, `split_tasks.json` `ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20`, `policy.md` `2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467`.
- Versions: Python 3.13.5, litellm 1.82.6, exchange-replay 0.1.0.
- Models: agent `gemini/gemini-3.1-flash-lite`, customer `gemini/gemini-3.1-flash-lite`, judge `gemini/gemini-3.1-flash-lite`.
- Trials per task: 1. Free-tier mode (billing not verified by the runner); calls run one at a time with an output cap of 8,192 tokens, paced at 12.0 RPM.
- Cost, estimated from token use at $0.0/M input and $0.0/M output tokens, not read from a bill: $0.00 over 479 calls (agent $0.00, customer $0.00, judge $0.00). 2 calls raised or returned no usage and are charged at their bound. **Reconcile with the provider's bill before publishing this as actual cost.**
- Tokens by role: agent 2,128,584 in / 20,621 out; customer 2,231,530 in / 23,992 out; judge 35,736 in / 1,187 out.
- Cohort: 32 of the 40 test tasks are outside the original eight-case development set; the other 8 were inspected while the agent was built. Reference paths of all of them were replayed without a model.

**The run stopped early:** daily free-tier limit reached (litellm.RateLimitError: litellm.RateLimitError: geminiException - {)

The run completed 25 of 40 cases, with 7 passes among the completed cases. The full split was not scored.

## Gated agent (Exchange Replay)

Trials: 28; unfinished at the spend ceiling: 0; errored or ungraded (not finished): 3.

| Task set | pass^1 |
| --- | --- |
| All test tasks | n/a (25 of 40 tasks have enough finished trials) |
| Tasks outside the development set | n/a (19 of 32 tasks have enough finished trials) |
| Inspected exchange tasks | n/a (6 of 8 tasks have enough finished trials) |

Per-action passes (finished trials on tasks whose reference path uses the action):

| Action | Passed | Trials |
| --- | --- | --- |
| `cancel_pending_order` | 0 | 2 |
| `exchange_delivered_order_items` | 0 | 7 |
| `modify_pending_order_address` | 0 | 2 |
| `modify_pending_order_items` | 1 | 5 |
| `modify_pending_order_payment` | 0 | 1 |
| `modify_user_address` | 1 | 3 |
| `return_delivered_order_items` | 1 | 5 |

Gate counts: blocks 0, commits 8, customer_confirms 8, invalid_proposals 3, proposals 28, refused_unapproved 0, supervisor_rejects 0.
