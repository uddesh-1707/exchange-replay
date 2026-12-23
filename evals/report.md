# Evaluation report — Exchange Replay

## Status

- **Live model evaluation: NOT RUN (unauthorized).** No live model calls were authorized.
- **Offline scripted harness: RUN in the deterministic tests.** Earlier figures used invented inputs and must not be treated as benchmark or comparison results.

## Protocol

The custom comparison uses retail test cases 9, 18, 27, 45, 49, 70, 77 and 94 from tau2-bench revision `9daa383b5fe51615248e320759c86a9e100ba5fa`. The selected inputs come from [tasks.json](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/retail/tasks.json) and [db.json](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/retail/db.json). The local fixture contains selected task instructions, order lines, product options and expected exchanges, not the full upstream database. The manifest records a digest of each selected fixture. Synthetic stale-stock and restart drills belong outside the base matrix. This is not an official benchmark score.

The scripted adapter starts from a simplified final request; it does not simulate the full upstream conversation or reproduce an official benchmark run. The held-out inputs, including case 45, were inspected while implementing and testing this adapter and therefore are no longer untouched holdouts. The runtime currently emits no customer communications, so the scorer must mark cases 45 and 70 unsuccessful even when their exact exchanges commit.

The offline harness records observed tool calls, arguments and outcomes, checks persisted exchange terms and required communications, and reports case 0 fault drills (a demo stock change and restart on the pinned case) separately from base metrics. Scripted results do not measure live model instruction-following. Run `python -m evals.runner` locally to produce current results; no historical numeric comparison is asserted here.
