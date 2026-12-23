# Evaluation Report — Exchange Replay

## Status

- **Live Model Evaluation:** **NOT RUN (unauthorized)** — no live LLM API keys or paid model runs were authorized for this build.
- **Offline Scripted Harness:** **VERIFIED** across the 8-case × 3-trial matrix (`24` trials per configuration) in isolated temporary SQLite databases.

## Pinned Protocol

- **Upstream Reference:** `tau2-bench` retail domain at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`
- **Development Case:** `train` case `0`
- **Held-Out Exchange-Only IDs:** `9, 18, 27, 45, 49, 70, 77, 94` (3 trials per case per configuration)
- **Configurations:** `plain_react` vs `guided_recovery` (sharing the same read-only MCP tools, `retail-v1` policy, authoritative write guard, and 12-call step budget)
- **Disclaimer:** Custom adapted comparison with synthetic fault drills (`18, 49, 94`) separated from base cases; not an official `tau2-bench` leaderboard score.

## Offline Harness Results (Scripted Mode Only)

| Metric | `plain_react` (Offline) | `guided_recovery` (Offline) |
| --- | --- | --- |
| Task Success | 18/24 (0.75) | 24/24 (1.0) |
| Tool Accuracy | 1.0 | 1.0 |
| Appropriate Escalation | 6/6 (1.0) | 6/6 (1.0) |
| Unnecessary Escalation | 6/18 (0.3333) | 0/18 (0.0) |
| `pass^3` | 6/8 (0.75) | 8/8 (1.0) |
| Paired Stale-Case Recoveries (`18, 49`) | 0/6 | 6/6 |
| Paired Restart Recoveries (`94`) | 3/3 | 3/3 |
| Total Supervisor Touches | 18 | 24 |
| Run Errors | 0 | 0 |

*Note: Offline scripted results verify harness mechanics, isolated state, shared MCP/guard execution, and deterministic recovery; they do not measure live LLM instruction-following.*
