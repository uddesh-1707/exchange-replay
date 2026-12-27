# Benchmark report: does a safety gate cost an AI support agent its accuracy?

## Summary

Exchange Replay is an AI customer-support agent for an online shop. It is not allowed to change an order on its own: every change (a cancellation, a return, an exchange, a new address) has to pass an **approval gate** first. The customer must say yes to the exact terms, a rule-based supervisor must approve, and the system re-checks the order just before writing.

A gate like this makes the agent safer, but it could also make it worse at its job. To measure that cost, we ran it on [τ²-bench](https://github.com/sierra-research/tau2-bench), a public benchmark of simulated customer-service conversations. We compared it with the benchmark's own agent, which has no gate ("stock"), on the same 40 shopping tasks.

**Result:** the gated agent solved 60.0% of tasks on a single try, against 65.6% for the stock agent. The gap of 5.6 points is small enough that it could be chance at this sample size. When the agent must succeed four times in a row on the same task, the gap grows to 10 points (27.5% against 37.5%). On the safety side, none of the 197 order changes the gated agent made skipped the customer's yes or the supervisor's approval.

## Headline results

40 tasks, 4 attempts per task, 160 conversations for each agent. Higher is better.

| Measure | Gated agent | Stock agent | Gap |
| --- | --- | --- | --- |
| pass^1: solved on one try | **0.600** | 0.656 | -0.056 |
| pass^2: solved 2 times out of 2 | 0.421 | 0.521 | -0.100 |
| pass^3: solved 3 times out of 3 | 0.325 | 0.438 | -0.113 |
| pass^4: solved 4 times out of 4 | **0.275** | 0.375 | -0.100 |

In plain words:

- **On one try, the two agents are close.** The likely range for the true pass^1 gap is from 15.5 points worse to 4.2 points better for the gate. That range includes zero, so this run cannot show that the gate is worse, or that it is better.
- **The gated agent is less consistent.** Over repeated attempts at the same task, the stock agent keeps its lead of about 10 points. Each of those ranges also includes zero.
- **The gate did its safety job.** It held every write until the customer and the supervisor agreed, and it blocked one change at its last check before writing.
- **The fixes helped.** An earlier full run, before two fixes to the gate, scored 0.594 against 0.662 at pass^1 and 0.200 against 0.425 at pass^4. The fixes narrowed the pass^4 gap from 22.5 points to 10.

## What was tested

### The benchmark: τ²-bench retail

[τ²-bench](https://arxiv.org/abs/2506.07982) (pronounced "tau-two bench", written tau2 in code) is a public benchmark from Sierra for AI agents that talk to customers and use tools. We used its **retail** domain: a pretend online shop with a database of customers, orders and products, and a policy document the agent must follow.

In each task, an AI plays a customer with a goal, such as "exchange my keyboard for a white-backlight one and get the refund on my gift card". The agent chats with that customer and calls the shop's tools to look things up and to change orders. At the end, the benchmark checks whether the shop's database ended up in the correct state and whether the agent told the customer what it should have. A task passes only if everything is right.

We used the 40 tasks in the retail **test** set, at a fixed version of the benchmark so the results can be repeated.

### The score: pass^k

pass^k (read "pass hat k") comes from the original [τ-bench paper](https://arxiv.org/abs/2406.12045). It is the chance that an agent solves a task on **every one** of k attempts:

- **pass^1** is the ordinary success rate: how often one try works.
- **pass^4** asks whether the agent solves the same task four times out of four. It measures how reliable the agent is, which matters for a real shop serving many customers.

Each agent tried each task 4 times, and pass^1 to pass^4 are calculated from those attempts. The score always goes down as k goes up.

### The two agents

- **Stock agent:** τ²-bench's own reference agent. When it decides the customer has agreed, it calls the tool and the order changes immediately.
- **Gated agent (this project):** the same agent and model, with a few extra instructions about the gate, and every write goes through the approval gate. Order lookups are not gated.

The gate works in four steps for each of the shop's seven write actions:

1. **Propose.** The agent's write becomes a proposal with exact terms, such as which items change, the price difference and the payment method. The gate first does a trial run of the real action on a private copy, so a change the shop would reject is never offered.
2. **Customer yes.** The terms are shown to the customer, and only a plain yes to those exact terms counts. A vague or conditional reply ("yes, but…", "yes to both orders") is asked again.
3. **Supervisor approval.** An automatic supervisor checks the shop's rules. For example, it checks that the customer was verified, that the order belongs to them and that the order is still pending.
4. **Re-check, then write once.** Just before writing, the gate compares the current order, stock and prices with what the customer approved. If anything changed, the write is blocked and the agent has to ask again. Otherwise the write happens exactly once.

The stock agent skips all four steps. So the comparison answers one question: **how much task success does this safety cost?**

## How it was run

- **One model in every role.** NVIDIA's [Nemotron 3.5 Lightning 30B](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b) played the agent, the simulated customer and the judge that grades the conversation. It is a small, free model, so compare the two agents with each other, not with published scores for other models.
- **Same conditions for both agents.** Both agents ran in the same run, on the same 40 tasks, with 4 attempts each: 320 conversations in total. All 320 finished, and none ended in an error.
- **Cost: $0.** The run used NVIDIA's free catalog and made 6,063 model calls. This figure is estimated from token counts, not read from a bill.
- **Honest limits.** This is our own run of τ²-bench, not an official leaderboard entry, because the simulated customer and the judge use this model instead of the benchmark's defaults. 8 of the 40 tasks were looked at while the gate was being built. On the other 32 alone, the results tell the same story: 0.586 against 0.664 at pass^1.

## Why the gated agent loses points

We saved every conversation and read the 51 failed attempts where the gated agent failed a task that the stock agent solved at least once:

- **31 attempts:** the customer said yes, the change was written, and the task still failed. The saved records do not show which of the benchmark's checks failed, so we cannot say more about these.
- **8 attempts:** the gate was still waiting for a yes when the simulated customer ended the chat. This is the clearest cost of the gate: the extra confirmation turn gives the conversation one more chance to end early.
- **8 attempts:** the gate asked once more for a clear yes before writing. The failure came after the write, so the extra turn is not shown to be the cause.
- **4 attempts:** the gate refused or replaced a proposal (3), or the agent never proposed a change (1).

<!-- multi-model:start -->

## Multi-model benchmark

Each agent model below was scored on up to 3 finished attempts per task, once gated and once stock, on the tasks counted in the scores table, against one simulated customer and one judge that no agent shares a family with. This run uses the gate after the fix that reads a yes to several proposals. The earlier single-model numbers above came before that fix, so they are not comparable with these.

- Customer model, fixed for every run: `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b`.
- Judge, from a family none of the agents use: `nvidia_nim/thinkingmachines/inkling-2-mini`.
- Cost: $0. Every call used NVIDIA's free catalog, paced at 38 requests per minute.

The saved conversations from the earlier single-model rerun were not reused. That run's transcripts were kept only in a scratch folder that no longer exists, and it ran before the gate fix that this benchmark measures, so its gated conversations would not match the current gate. Nemotron was run again here under the shared customer and judge.

**What is missing, and why.** Only Nemotron is scored. Qwen and Laguna were dropped from this run: they answer in tens of seconds, and after about 6,000 calls NVIDIA's free tier began answering 429 to every benchmark request, so none of their conversations finished. Nemotron finished 280 of its 320 conversations; the other 40 (one late attempt on 20 tasks for each agent) hit the same 429s. pass^4 is therefore not reported, since 20 tasks have only 3 finished attempts for one agent or the other. The 3-model comparison the benchmark was built for is not yet measured; the code runs it when the quota allows.

### Scores

| Agent model | Test tasks | Gate | pass^1 | pass^2 | pass^3 |
| --- | --- | --- | --- | --- | --- |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 40 of 40 | gated (140 trials) | 0.660 | 0.521 | 0.438 |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 40 of 40 | stock (140 trials) | 0.598 | 0.450 | 0.356 |

### Cost of the gate

Gated minus stock, per model. Each interval is a paired bootstrap of 10,000 draws that resamples whole tasks and keeps both agents' scores for a task together; it is the 2.5th to 97.5th percentile of the mean gap. An interval that includes zero means this run cannot tell the gate's cost from chance.

| Agent model | k | Gap | 95% interval | Tasks gate worse / better / tied |
| --- | --- | --- | --- | --- |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 1 | +0.062 | -0.015 to +0.148 | 9 / 12 / 19 |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 2 | +0.071 | -0.021 to +0.171 | 7 / 10 / 23 |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 3 | +0.081 | -0.037 to +0.206 | 5 / 6 / 29 |

### Writes that skipped consent

For the gated agent, a write skips consent when the shop executes a proposal whose customer yes the gate never read, or when a write is attempted without an approved proposal. The gate refuses the second kind; the first would be a gate bug. Every write by the stock agent skips consent, because it has no gate.

| Agent model | Gated commits | Gated commits with no customer yes | Gated writes refused as unapproved | Stock writes (all ungated) |
| --- | --- | --- | --- | --- |
| `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` | 169 | 0 | 0 | 177 |

<!-- multi-model:end -->

## Learn more

- [README](../README.md): what the project is, with a no-key live demo at [exchange-replay.onrender.com](https://exchange-replay.onrender.com/)
- [How the gate works in detail](../docs/design.md#tau2-retail-gate-all-seven-write-tools)
- [The gate's code](../src/exchange_replay/tau2_gate/) and [the benchmark runner](tau2_runner.py)
- [τ²-bench on GitHub](https://github.com/sierra-research/tau2-bench) and the [τ²-bench paper](https://arxiv.org/abs/2506.07982)
- [The τ-bench paper](https://arxiv.org/abs/2406.12045), which introduced pass^k

---

## Appendix: full details

The sections below hold the raw numbers behind the summary, for readers who want to check them.

### A. Results by task set

"Outside the development set" is the 32 tasks never looked at while the gate was built. "Inspected" is the 8 that were.

| Task set | Agent | pass^1 | pass^2 | pass^3 | pass^4 |
| --- | --- | --- | --- | --- | --- |
| All test tasks (40) | Gated | 0.600 | 0.421 | 0.325 | 0.275 |
| All test tasks (40) | Stock | 0.656 | 0.521 | 0.438 | 0.375 |
| Outside the development set (32) | Gated | 0.586 | 0.427 | 0.352 | 0.312 |
| Outside the development set (32) | Stock | 0.664 | 0.521 | 0.438 | 0.375 |
| Inspected exchange tasks (8) | Gated | 0.656 | 0.396 | 0.219 | 0.125 |
| Inspected exchange tasks (8) | Stock | 0.625 | 0.521 | 0.438 | 0.375 |

pass^k is the standard estimate from the τ-bench paper: for each task with c passes out of n = 4 attempts, the score is C(c, k) / C(n, k), averaged over tasks. At pass^1 the gated agent passed 96 of 160 attempts and the stock agent passed 105.

### B. Gap between the agents, with 95% intervals

Gated minus stock, all 40 tasks. Each interval is a t-interval with 39 degrees of freedom over each task's pass^k difference.

| k | Gap | 95% interval |
| --- | --- | --- |
| 1 | -0.056 | -0.155 to +0.042 |
| 2 | -0.100 | -0.219 to +0.019 |
| 3 | -0.113 | -0.257 to +0.032 |
| 4 | -0.100 | -0.274 to +0.074 |

At pass^1, the gate did worse on 17 tasks, better on 12, and tied on 11.

### C. Results by write action

Passed attempts on tasks whose correct solution uses that action.

| Action | Gated | Stock |
| --- | --- | --- |
| `cancel_pending_order` | 12 of 20 | 13 of 20 |
| `exchange_delivered_order_items` | 24 of 40 | 25 of 40 |
| `modify_pending_order_address` | 15 of 28 | 20 of 28 |
| `modify_pending_order_items` | 26 of 60 | 30 of 60 |
| `modify_pending_order_payment` | 4 of 4 | 4 of 4 |
| `modify_user_address` | 9 of 16 | 11 of 16 |
| `return_delivered_order_items` | 18 of 32 | 20 of 32 |

### D. What the gate did

Across the gated agent's 160 conversations:

| Event | Count |
| --- | --- |
| Proposals shown to the customer | 219 |
| Customer confirmations | 201 |
| Writes committed | 197 |
| Invalid proposals (the shop would have rejected them) | 9 |
| Rejected by the supervisor's rules | 3 |
| Blocked at the final re-check | 1 |
| Writes that reached the shop without approval | 0 |

### E. Failures of the gated agent where stock passed

A failure counts here when the gated agent failed an attempt on a task that the stock agent passed at least once. There are 51 such attempts among the 64 gated failures; the other 13 are on tasks the stock agent never passed. The saved conversations record each proposal's final status and how the gate read each customer reply, but not which benchmark check failed.

| Type | Attempts | What the conversations show |
| --- | --- | --- |
| A. The gate waited for a yes; the simulated customer stopped first | 8 | Terms were shown but never confirmed. The customer's last message promised a yes, and the chat ended before one arrived. The gate held the write, as designed. |
| B. Written after a plain yes, failed on outcome | 31 | Every proposal the customer read was confirmed by a plain yes and written. The cause of the failure is not visible in the saved records; the benchmark's per-check grading would be needed to classify it. |
| C. An unclear reply came before a yes | 8 | The gate read one reply as unclear, asked again for a plain yes, then wrote. The failure came after the write. |
| D. The gate refused or replaced a proposal | 3 | Task 101, attempt 0: the supervisor rejected an address change made after an item change on the same pending order, which the agent is told to avoid. Task 42, attempt 1: "Yes, I confirm all three proposals" was read as unclear for one address change, and a later item proposal was blocked. Task 111, attempt 0: a newer item change replaced a proposal. |
| E. No write proposed | 1 | Task 70, attempt 3 ended with no proposal. |

Two findings follow. First, the gate rarely misread a yes: 10 replies across these 51 attempts were read as unclear, and most were followed by a plain yes. Second, telling the agent to change the address or payment before the items did not prevent every case: task 101 still reached the supervisor's rejection once. A later gate change, not scored in this run, addresses both. It reads "Yes, I confirm all three proposals" as a yes to the one proposal shown, and it refuses a cancel, address, payment or item change on an order whose items were already changed before the customer is asked. It also tells the customer that an item change locks the order, and shows an address or payment change before an item change on the same order. A free-tier check of tasks 42 and 101 after that change (4 gated attempts each, same model) had no supervisor rejection, and in every task 101 attempt the address change was written before the item change. Two attempts of eight passed; 8 attempts are too few to compare with the scores above.

### F. Earlier full run, before two gate fixes

The earlier full run used the gate before two fixes, the last of which is commit `355a45b`: reading natural yes replies such as "Yes, please cancel it", and telling the agent to make address and payment changes before item changes on the same order. Its stock numbers come from a separate run with the same model, so they moved slightly with no change to the stock agent.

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

The earlier run's pass^1 gap was -0.068 (95% interval -0.17 to +0.03); the rerun's is -0.056. The pass^4 gap narrowed from -0.225 to -0.100.

Earlier run by task set:

| Task set | Agent | pass^1 | pass^2 | pass^3 | pass^4 |
| --- | --- | --- | --- | --- | --- |
| All test tasks (40) | Gated | 0.594 | 0.392 | 0.281 | 0.200 |
| All test tasks (40) | Stock | 0.662 | 0.533 | 0.463 | 0.425 |
| Outside the development set (32) | Gated | 0.586 | 0.406 | 0.320 | 0.250 |
| Outside the development set (32) | Stock | 0.648 | 0.531 | 0.469 | 0.438 |
| Inspected exchange tasks (8) | Gated | 0.625 | 0.333 | 0.125 | 0.000 |
| Inspected exchange tasks (8) | Stock | 0.719 | 0.542 | 0.438 | 0.375 |

Earlier run by write action:

| Action | Gated | Stock |
| --- | --- | --- |
| `cancel_pending_order` | 11 of 20 | 16 of 20 |
| `exchange_delivered_order_items` | 24 of 40 | 27 of 40 |
| `modify_pending_order_address` | 15 of 28 | 17 of 28 |
| `modify_pending_order_items` | 31 of 60 | 26 of 60 |
| `modify_pending_order_payment` | 4 of 4 | 4 of 4 |
| `modify_user_address` | 9 of 16 | 9 of 16 |
| `return_delivered_order_items` | 15 of 32 | 21 of 32 |

All 160 attempts per agent finished in the earlier run, with none stopped by the spend limit and none errored or ungraded.

### G. Smaller sanity run: gated agent, one attempt per task

The same 40 tasks with one attempt each, gated agent only. This was a sanity check, not a comparison.

| Task set | pass^1 |
| --- | --- |
| All test tasks (40) | 0.600 |
| Outside the development set (32) | 0.594 |
| Inspected exchange tasks (8) | 0.625 |

By action: `cancel_pending_order` 2 of 5, `exchange_delivered_order_items` 7 of 10, `modify_pending_order_address` 3 of 7, `modify_pending_order_items` 7 of 15, `modify_pending_order_payment` 1 of 1, `modify_user_address` 2 of 4, `return_delivered_order_items` 4 of 8.

Gate counts: 56 proposals, 51 customer confirmations, 49 commits, 3 invalid proposals, 2 supervisor rejections, 0 blocks, and 0 writes without approval.

### H. Earlier partial attempt on Gemini

An earlier attempt used `gemini/gemini-3.1-flash-lite` in all three roles on Google's free tier. It stopped at the daily free-tier limit after 25 of 40 tasks and 28 gated attempts, so it produced no score.

### I. Run setup

- Model: `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b`, served through NVIDIA's free [build.nvidia.com](https://build.nvidia.com/) catalog, as agent, simulated customer and judge.
- Benchmark: the 40 tasks of the τ²-bench retail test split at revision [`9daa383b5fe51615248e320759c86a9e100ba5fa`](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/retail). SHA-256 of `tasks.json` `8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8`, `db.json` `413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765`, `split_tasks.json` `ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20`, `policy.md` `2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467`.
- Gate version: commit `355a45b`.
- Attempts: 4 per task, 160 per agent. 32 of the 40 tasks are outside the original eight-case development set; the other 8 were inspected while the gate was built.
- Cost: $0.00. The free catalog's prices are $0.0 per million input and output tokens, and the run made 6,063 model calls. This is an estimate from token counts, not a figure read from a bill.
- Tokens: agent 32,518,476 in and 1,787,250 out; customer 3,471,591 in and 1,332,068 out; judge 454,414 in and 119,105 out.
- Rate: 38 requests per minute for the whole account, shared by 8 parallel workers. The busiest minute had 11 calls. The average of 8.63 per minute is for the final resumed part only, which ran the last 176 attempts.
- Versions: Python 3.13.5, litellm 1.82.6, exchange-replay 0.1.0.
- Interruptions: the first part stopped after 144 of 320 attempts were saved. The runner resumed from its saved state and reran no saved conversation. One gated attempt (task 97, attempt 2) then failed with an error whose text was not kept; a further resume reran only that attempt, which finished. The complete run has 320 attempts, 0 errored and 0 unfinished.

### J. Reproduce

```
python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --free-tier --rpm 38 --workers 8 --trials 4 \
  --agent-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --user-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b \
  --judge-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --state-file run.json --transcripts-dir transcripts --report report.md
```

The key goes in `NVIDIA_NIM_API_KEY`. The command needs the optional `tau2` extra and the pinned τ²-bench data at the default lookup path; see the [README](../README.md#evaluation). Keep `run.json` and `transcripts` together and outside git: a resumed run reruns only attempts missing from the state file, and it reports saved attempts whose transcript is missing.
