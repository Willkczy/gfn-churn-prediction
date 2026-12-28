# <Milestone>: acceptance criteria

*Approved by the owner on YYYY-MM-DD. Not changed after that; the approval commit is in `log.md`. A miss is recorded as a
miss.*

## Correctness (must all hold; repaired until they do, at most two rounds)
| # | Criterion | Command | Expected |
|---|---|---|---|
| C1 | Lint and unit tests | `uv run ruff check src/ tests/ && OMP_NUM_THREADS=1 uv run pytest -q -rs` | Pass; `data` tests not skipped. They check the data in `data/processed/`, **not a new build** |
| C2 | The new dataset is valid | `uv run python -m src.dataset.validate --raw-dir <new raw> --processed-dir <new processed>` | All checks pass |
| C3 | Nothing after the cutoff reaches the features | In **every** raw event table (sessions, payments, subscription events): change, add and remove rows dated on or after the cutoff, the cutoff day itself included. In sessions that run across the cutoff: change every value that is known only when the session ends (`exit_type`, `disconnect_count`, `total_frame_drops`, `input_lag_ms`, `packet_loss_rate` and all `avg_…` columns), and the end time to another one after the cutoff. Keep the start time, the IDs and everything else known at the start. Build the features again | Bit for bit the same |
| C4 | | | |

## Results (measured once, never repaired)
| # | Measure | Data | Band or threshold | Why this value |
|---|---|---|---|---|
| R1 | Churn rate, in each of train, val and test | new build | | `validate` does not check it |
| R2 | | new test users, seed picked by the owner after the freeze | | |

**If a result misses its band:** <what happens then. Decide it now, not when the number is known.>

## Not decided by this
- <what the results will not show>
