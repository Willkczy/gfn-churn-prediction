# Next data version: log

*Coordinator only. Reviewers do not read this file.*

- Branch: `feature/next-data-version`, from `develop` at `0f72681`
- Approval commit of spec and acceptance criteria: `22ec577` (2026-12-28)
- Commit of the accepted acceptance tests (step 2): `<hash>`
- Orca Run: `run_5d7fdbc5daf7`

## Models of the workers
Set by the owner on 2026-12-28. Passed to `worker-start` with `--model` and `--effort`.

| Role | Agent | Model | Effort |
|---|---|---|---|
| Acceptance tests (step 2), implementation and fixes (steps 3, 5) | claude | `claude-opus-5-6` | high |
| Reviewer 1 (step 4), recompute (step 8) | codex | `gpt-6.3-astra` | medium |
| Reviewer 2 (step 4) | claude | `claude-fable-5-2` | high |
| Data build, training, freeze (step 6) | claude | `claude-sonnet-5-6` | medium |
| Write-up (step 9) | claude | `claude-opus-5-6` | medium |

The reviewer of the claims in step 9 is not in the owner's list. Proposed to the owner with the spec: codex with the settings
of reviewer 1.

`src/dataset/validate.py` is on the list of protected files in `agents/coordinator.md`. The spec allows changes to it, so it is
left out of that check in this milestone.

## Owner's decisions
| Date | Question | Decision |
|---|---|---|
| 2026-12-28 | Order: next data version before M10, or M10 first with the known leak | Next data version first: the owner started this milestone |
| 2026-12-28 | Models and effort of the workers | See the table above |
| 2026-12-28 | Who is predicted | Only users with at least one session starting in weeks 7–8 (the last two weeks before the cutoff) |
| 2026-12-28 | AUC band | Same band as v2, 0.85–0.93 for XGBoost, on the new test users. No tuning of the difficulty; a miss is a miss |
| 2026-12-28 | Models | The same five models and the same recommendation rule, 20 seeds each, two new populations |
| 2026-12-28 | Problems found on 2026-12-28 that were not in `STATUS.md` | Fix all three: events dated after a cancel, overlapping sessions, refunds without a date |
| 2026-12-28 | `spec.md` and `acceptance.md` | Approved as written, with the commit and the start of the acceptance-test worker |

## Tasks
| # | Task | Agent | Dispatch | Result | Next step and why |
|---|---|---|---|---|---|
| 1 | Acceptance tests (step 2), `workers/01-acceptance-tests.md`, worktree `v3-acceptance-tests`, from `496e04b` | claude, `claude-opus-5-6`, high | `ctx_0696e3aff616` (task `task_cf2c0ac07b64`) | running since 2026-12-28 | |

## Findings
| # | Found by | Finding | Severity | Confirmed? | Fixed in |
|---|---|---|---|---|---|

## Freeze
- Commit: `<hash>`; model checksums: `<file>`
- Test seed, picked by the owner after the freeze: `<seed>`, on YYYY-MM-DD

## Was it worth it?
Fix rounds: · Findings confirmed / rejected: · Found only by one reviewer: · Errors found after the merge:
