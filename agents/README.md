# How agents work together here

One main session talks with the owner and coordinates. It hands work to Orca workers, reads their reports and decides
what comes next. **One agent writes, several check.** The pipeline is serial (data → features → training → evaluation),
and what is hard here is knowing whether a result can be trusted, not writing it fast.

```text
owner ⇄ main session (coordinator)
          ├─ implementer      writes, one at a time
          ├─ reviewers        read only, in parallel, one of them another model (Codex)
          └─ recomputer       checks the numbers with its own code
```

**Use it for** a milestone with a result that must be trusted, or a change to features, labels, splits or evaluation.
**Do not use it for** small fixes, documentation or questions. One session is cheaper and just as good.

## Start a milestone
1. Open a new Claude session in the primary checkout and say:
   `/orchestration Read agents/coordinator.md and start the milestone "<name>".`
2. Write `tasks/<name>/spec.md` and `acceptance.md` with it, from `tasks/_template/`.
3. Approve both. From then on the coordinator runs the steps below.

## Steps of a milestone

| # | Step | Who | Ends with |
|---|---|---|---|
| 1 | Spec and acceptance criteria | Coordinator with the owner | **Owner approves**, committed |
| 2 | Acceptance tests, from the spec alone | Test author (implementer template) | Tests that fail for the right reason |
| 3 | The change | Implementer | Commit, raw evidence |
| 4 | Review | Two reviewers in parallel, one of them Codex | Findings with a reproduction |
| 5 | Fix, at most 2 rounds | The same implementer; the same reviewer rechecks only its findings, on the fix commit | No confirmed finding open, or **owner decides** |
| 6 | Data build, training, freeze | One worker, one heavy job at a time | Frozen settings committed, checksums of the models |
| 7 | Score once on new test users | Coordinator. **The owner picks the seed only after the freeze** | Results file |
| 8 | Recompute the numbers | Another model, own code | Same numbers, or a finding |
| 9 | Write up, PR to `develop` | Implementer, then a reviewer for the claims | **Owner merges** |

Skip steps that do not apply: a change without training ends after step 5 and the PR.

After steps 5, 6 and 8 and after the merge the coordinator removes the worktrees that are done (`coordinator.md`, "Remove
finished worktrees"). Nothing else does.

**The loop repairs correctness, never metrics.** There is no "until the AUC is high enough". A missed criterion is recorded
as missed.

## Who sees what

| Role | Gets | Does not get | Returns |
|---|---|---|---|
| Coordinator | `STATUS.md`, spec, reports | Full logs, large pieces of code | Decisions, next task |
| Implementer | Spec, the sections it names, required reading | History of other milestones | Commit, evidence, what is unverified |
| Reviewer | Spec, acceptance criteria, diff | The author's reasoning, `log.md` | Reproducible findings |
| Training worker | Frozen settings, commands | The test seed | Paths of result files, short summary |

Workers see only what is **committed** on their base branch, plus the ignored files in `.worktreeinclude`. They never see
the conversation: a decision made in chat does not exist until it is in a file.

## Is it worth it?
`log.md` keeps, for each milestone: rounds, findings confirmed and rejected, and errors found after the merge. If a
reviewer confirms nothing in several milestones, drop it.

## Files
- `coordinator.md` — instructions for the main session
- `implementer.md`, `reviewer.md` — task templates for workers
- `../tasks/_template/` — spec, acceptance criteria and log of one milestone
- `../.worktreeinclude`, `../orca.yaml` — what a new worktree gets
- `../src/tools/worktrees.py` — lists worktrees and removes the finished ones without losing results
