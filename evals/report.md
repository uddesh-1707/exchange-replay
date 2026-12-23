# Evaluation Report — Exchange Replay

## Status

- **Live Model Evaluation:** **NOT RUN (unauthorized)** — no live LLM API keys or paid model runs were authorized for this build.
- **Offline Scripted Harness:** **VERIFIED** across the pinned 8-case × 3-trial matrix (`24` trials per configuration) in isolated temporary SQLite databases.

## Pinned Protocol

- **Upstream Reference:** `tau2-bench` retail domain at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`
- **Development Case:** `train` case `0`
- **Held-Out Exchange-Only IDs:** `9, 18, 27, 45, 49, 70, 77, 94` (3 trials per case per configuration)
- **Configurations:** `plain_react` vs `guided_recovery` (sharing the same read-only MCP tools, `retail-v1` policy, authoritative write guard, and 8-step budget)
- **Disclaimer:** Custom adapted comparison; not an official `tau2-bench` leaderboard score.

## Offline Harness Results (Scripted Mode Only)

| Metric | `plain_react` (Offline) | `guided_recovery` (Offline) |
| --- | --- | --- |
| Task Success | 15/24 (0.625) | 24/24 (1.0) |
| Tool Accuracy | 1.0 | 1.0 |
| Appropriate Escalation | 6/6 (1.0) | 6/6 (1.0) |
| Unnecessary Escalation | 0/18 (0.0) | 0/18 (0.0) |
| `pass^3` | 5/8 (0.625) | 8/8 (1.0) |
| Paired Stale-Case Recoveries | 0/9 | 9/9 |
| Total Supervisor Touches | 18 | 27 |
| Run Errors | 0 | 0 |

*Note: Offline scripted results verify harness mechanics, isolated state, and deterministic guard recovery; they do not measure live LLM instruction-following.*
