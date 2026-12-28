# <Milestone>: acceptance criteria

*Approved by the owner on YYYY-MM-DD, commit `<hash>`. Not changed after that. A miss is recorded as a miss.*

## Correctness (must all hold; repaired until they do, at most two rounds)
| # | Criterion | Command | Expected |
|---|---|---|---|
| C1 | Lint and unit tests | `uv run ruff check src/ tests/ && OMP_NUM_THREADS=1 uv run pytest -q -rs` | Pass; `data` tests not skipped |
| C2 | Dataset is valid | `uv run python -m src.dataset.validate --raw-dir … --processed-dir …` | All checks pass |
| C3 | Nothing after the cutoff reaches the features | Change every value that is only known after the cutoff, in sessions that start after it **and** in sessions that run across it. Build the features again | Bit for bit the same |
| C4 | | | |

## Results (measured once, never repaired)
| # | Measure | Data | Band or threshold | Why this value |
|---|---|---|---|---|
| R1 | | new test users, seed picked by the owner after the freeze | | |

**If a result misses its band:** <what happens then. Decide it now, not when the number is known.>

## Not decided by this
- <what the results will not show>
