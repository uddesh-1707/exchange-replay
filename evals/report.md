# Evaluation report — Exchange Replay

## Status

- **Live model evaluation: NOT RUN (unauthorized).** No model call was made and no model spend was approved.
- **The tables below are scripted-driver results.** The scripted driver reads structured options with fixed rules. They prove the harness, scorer and fixtures work; they are not model scores and say nothing about instruction-following.
- Fault drills run on train case 0 in their own section and are not part of any score.

## Versions

- Benchmark: tau2-bench retail at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`; upstream `tasks.json` SHA-256 `8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8`, `db.json` SHA-256 `413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765`.
- Case set: `held_out`, ids 7, 10, 12, 50, 75, 80, 106; transfer-to-human ids: 10, 12, 50.
- Driver / model: `scripted-no-key`; policy version `retail-v1`; trials per case per loop: 3.
- Fixture SHA-256 (canonical JSON of each pinned case):

  - case 7: `9a82e6168d53ebf9061b11b2db5d5bec9da9a7fdc3e26a5bfff5e1f336cdf8b5`
  - case 10: `6784932d71fbde167d8a3cb25721b39cb8f75352a95a95ea0e925fe80e4e05dc`
  - case 12: `221170192c3c96041fe7f40c5dcb610ad248ed1577211b9436f035f475fd4950`
  - case 50: `a90754da26f14bf06fb9696b7c33a1909f2823def59b975e4942cf9e0140af3a`
  - case 75: `899d32ffdd99683eb6ccdda912a89cc2c75aafeb68a5ccff5a373eec6f336715`
  - case 80: `3ea4f7f6ff0cdf2d7cfe5f4105a9c2968495873319609cc726d025e3f40bcf3d`
  - case 106: `64c151c070f398326c5ede7e8814f5b97a7d7b6500bcd8c21339b80ff9e4d6ef`

## Provenance and adapter

The held-out set is frozen in `evals/frozen_holdout.json`, with each case's fixture digest and the digest of the typed adapter request. It was first frozen, with the fixture builder `evals/build_pinned.py`, in one commit before any harness run on these cases, and task 93 was replaced by task 7 in a second commit, also before any run on task 7. It holds three tasks whose upstream reference path ends in a transfer to a human with no database write (10, 12, 50) and four exchange tasks that must not escalate (7, 75, 80, 106). I read the instructions and reference actions of every candidate task to choose and build them; no scripted or live driver had run on these ids at the freeze. Task 93 shared its catalog and target variant with inspected task 94, so task 7 took its place; task 7 shares its customer, order and product with inspected task 9 but has a different target variant, and its preference ranks three in-stock lamps by power source (AC adapter, then battery, then USB). Task 26 was left out because its reference path also commits a return the exchange agent cannot perform. The agent has no return or cancellation tool, so on the transfer tasks the expected outcome is the handoff alone, not the full upstream conversation.

The earlier eight cases (9, 18, 27, 45, 49, 70, 77, 94) were inspected while the adapter, scorer and drivers were developed and tested, and all set `requires_escalation` to false, so escalation read 0/0. They are no longer held out: they stay as scripted regression data (`python -m evals.runner --set development`) and are not used for any score reported here.

This is a custom adapted comparison, not a tau2-bench score. Each case starts from a simplified fixed request typed from the task instructions: the simulated customer, clarifying questions, changes of mind and payment choices are not reproduced (for example, case 80's instruction to pay with a gift card is not given to the agent, and cases 9 and 18's reversals are not played).

## Results

| Metric | Plain loop | Guided recovery |
| --- | --- | --- |
| Task success | 21/21 = 1.00 | 21/21 = 1.00 |
| Tool accuracy, consequential calls | 54/54 = 1.00 | 54/54 = 1.00 |
| Appropriate escalation (transfer cases) | 9/9 = 1.00 | 9/9 = 1.00 |
| Unnecessary escalation (exchange cases) | 0/12 = 0.00 | 0/12 = 0.00 |
| pass^1 | 1.00 over 7 cases | 1.00 over 7 cases |
| pass^2 | 1.00 over 7 cases | 1.00 over 7 cases |
| pass^3 | 1.00 over 7 cases | 1.00 over 7 cases |
| Run errors | 0/21 | 0/21 |

Consequential calls are the order, catalog and variant lookups the agent steers, every proposal, and a handoff; the customer lookup and the argument-free policy read are left out because they cannot be chosen wrongly. A proposal on a transfer case or a handoff on an exchange case counts as an incorrect call. pass^k is the chance that k of a case's 3 trials, drawn without replacement, all pass, averaged over cases; pass@k, any one of k passing, is a different and easier measure. pass^4 and pass^5 are not reported: they need five trials per case, which needs separate approval of the extra spend. Task success needs the exact exchange or, on a transfer case, a handoff with a reason and an untouched order; exchange cases also need the proposal and the customer messages the policy requires, stored by the runtime. With no fault injected the two loops take the same path, so the base matrix compares them only through model variation; the stale-quote difference appears in the fault drills.

## Run errors

None.

## Failure patterns

No model trial ran, so there is no model failure pattern to report. The scripted driver's failed trials, if any, are listed for the scorer's sake only.

- No failed trials.

## Fault drills (scripted, not model scores)

- guided_recovery/restart: recovered 3/3
- guided_recovery/stale_stock: recovered 3/3
- plain_react/restart: recovered 3/3
- plain_react/stale_stock: recovered 0/3
