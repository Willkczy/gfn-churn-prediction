# Next data version (`v3`): acceptance criteria

*Approved by the owner on 2026-12-28; the approval commit is in `log.md`. Changed once since then, by the owner on
2026-12-28, before the real data was built or any model was trained on it: in C4, a session that ends exactly at the cutoff no
longer counts as ended. A miss is recorded as a miss.*

`<build>` is a folder with `raw/` and `processed/`. In steps 3–5 it is the trial build (50,000 users, generator seed 7), in step 6 the
real one (seed 42). C1–C8 must hold on both.

## Correctness (must all hold; repaired until they do, at most two rounds)
| # | Criterion | Command | Expected |
|---|---|---|---|
| C1 | Lint and unit tests | `uv run ruff check src/ tests/ && GFN_DATA_DIR=<build> OMP_NUM_THREADS=1 uv run pytest -q -rs` | Pass. The `data` tests run on `<build>` and are not skipped; only the Spark tests are. The churn band test counts under R1, not here |
| C2 | The dataset is valid | `uv run python -m src.dataset.validate --raw-dir <build>/raw --processed-dir <build>/processed` | All checks pass, the new ones of the spec included |
| C3 | Nothing after the cutoff reaches the features | In **every** raw event table (sessions, payments, subscription events): change, add and remove rows dated on or after the cutoff, the cutoff day itself included. In sessions that run across the cutoff: change every value that is known only when the session ends (`exit_type`, `disconnect_count`, `total_frame_drops`, `input_lag_ms`, `packet_loss_rate` and all `avg_…` columns), and the end time to another one after the cutoff. In payments made before the cutoff and refunded on or after it: change `refund_date` to another date on or after the cutoff, and `status` to `success` with no `refund_date`. Keep the start time, the IDs and everything else known at the cutoff. Build the features again | Bit for bit the same. The data used has at least 100 running sessions and 20 such refunds |
| C4 | Quality columns come from ended sessions only | Compute the eight columns again from `<build>/raw` without the project's feature code | Equal for all users and weeks (tolerance 1e-9); null exactly where no session of that week ended before the cutoff |
| C5 | The right users are predicted | Count again from `<build>/raw`: users with a session starting from 2024-02-12 to before 2024-02-26 | Exactly the users in the XGBoost files and in the LSTM files, each in one split |
| C6 | Sessions of a user are in order | From `<build>/raw`: (a) no session starts before the previous one ended; (b) starts at least 5 minutes apart; (c) `session_id` order = time order; (d) for hardcore, regular and casual users, each persona on its own: mean time from the start of a session with exit type crash or disconnect to the start of the user's next session, divided by the same for sessions with a normal exit | (a)–(c) no exception; (d) above 1.20 for each of the three. Measured on v2: 1.02, 1.06, 1.10. With the skip applied in time order to the v2 sessions (an approximation of the new rule): 1.38, 1.42, 1.44 |
| C7 | Subscription events are possible | From `<build>/raw`, in the order (`event_date`, `event_id`) | Every rule of the spec's section "Subscription events" holds for every user |
| C8 | Payments | From `<build>/raw`: third monthly payment of paying about_to_churn users, and of all other paying users; `refund_date` | 45–55% have it; 100% of the others. `refund_date` is 1–14 days after the payment exactly for refunded payments, otherwise null |
| C9 | What must not change | Generate `users`, `game_catalog`, `payments`, the hot weeks and the decay profiles with seed 42 and compare with v2 (`data/raw`) | `users` and `game_catalog` identical; hot weeks 8 and 9 with the same multipliers; same decay profiles; `payments` identical without the skipped third payments, `payment_id` and `refund_date` |
| C10 | Spark tests | The Spark command in `AGENTS.md`, plus the Spark tests among `tests/test_v3_*.py` | Pass, nothing skipped |
| C11 | The smoke test still works | The steps of `.github/workflows/training-smoke.yml`, run locally in a scratch folder | Pass with unchanged floors. If only a floor is missed: do not lower it, report it, the owner decides |
| C12 | Earlier results are untouched | `git diff <approval commit> -- docs/model_comparison_frozen.json docs/model_comparison.md src/models/evaluate.py`; checksums of `models/`, `data/raw/` and `data/processed/` in the primary checkout before and after | No difference |

## Results (measured once, never repaired)
| # | Measure | Data | Band or threshold | Why this value |
|---|---|---|---|---|
| R1a | Churn rate, all 50,000 users | `v3`, seed 42 | 13–18% | The v2 band, which was set for all users. v2 has 13.62% |
| R1b | Churn rate of the predicted users, in each of train, val and test | `v3`, seed 42 | 12–18% | v2 data gives 13.13% for these users. The lower end is one point below the old band, because leaving out inactive users takes out a group with about 30% churn. Set knowing the v2 number |
| R2 | ROC-AUC of XGBoost (model A), mean of the 20 seeds | each new population, predicted users | 0.85–0.93 in **both** | The v2 band, by the owner's decision. Known beforehand: the same model on v2.1 had 0.922 and 0.910 on populations 1001 and 1002, but v2 missed the band on its own test split (0.9400). Meeting it here does not repair that miss |
| R3 | Recommended model by the rule of `docs/model_comparison_plan.md` | each new population | none, recorded | If the populations disagree, both are reported and none is picked |
| R4 | PR-AUC of the LSTM minus XGBoost on weekly values, 95% range | each new population | "Separated" only if the range excludes 0 in **both**, on the same side; otherwise "not separated" | The open question of the last comparison |
| R5 | Reported without a threshold: the secondary measures of the plan, the analysis inside about_to_churn, and the score without a model (fewest sessions in weeks 7–8) | each new population | none | `docs/phase7_retraining.md` asks to compare with a rule without a model every time |

**If a result misses its band:**
- **R1a or R1b:** stop before training. The miss is recorded and the owner decides whether to go on with this data. The generator is
  not adjusted and no other seed is tried.
- **R2:** the miss is recorded in every document that uses `v3`. The comparison (R3–R5) is reported all the same. Whether `v3` is used
  is the owner's decision, and a waiver is not a pass.
- **A bug found after scoring:** it is fixed, and both sets of numbers are reported.

## Not decided by this
- Whether the Phase 4 criterion would be met on `v3`. It stays **not met**.
- Whether `v3` models are better or worse than `v2.1` models. The users and the sessions differ.
- How the models do in a later period, with another wave of leavers, or on real players.
- What each fix changes on its own. All of them are made at once.
