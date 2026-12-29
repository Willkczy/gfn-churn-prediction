One of your acceptance tests passes on the owner's Mac and fails on GitHub (Linux, x86-64), in PR #17: `tests/test_v3_generation.py::test_c9_decay_profiles_are_the_ones_of_v2`. The data is not the reason.

**Cause, shown by the coordinator** (`/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_checks/final/ci_rounding.py`): `rng.uniform(low, high)` calculates `low + range * random`. The Mac's processor rounds that once, the one on GitHub twice. Calculated in two rounded steps, the checksum here is exactly GitHub's `01ce3826d3eb…c1c73243ea322`; rounded once, it is your `PROFILES_V2`. 392 of 7,429 values of `decay_floor` differ, by at most 5.6e-17. The onset weeks are equal. `checksum` takes the values as text with all digits, so it sees that.

**Do:** in your worktree, `git switch -c Willkczy/v3-acceptance-tests-3 feature/next-data-version`. Make the check independent of this rounding, with a tolerance far below anything that matters (for example `decay_floor` rounded to 12 digits before the checksum), and derive the new expected value from the **v2** code (`develop`, commit `0f72681`), not from the current one. Say in a comment why. Look for the same problem in your other checksums and exact comparisons of calculated floats; the other 459 tests pass on GitHub.

The criterion C9 does not change, and the test must stay as strict otherwise.

**You may edit** only `tests/test_v3_*.py`.

**Done when:**
- the test passes with the values rounded once and with those rounded twice, shown by a script
- it still fails if one `decay_floor` changes by 1e-6, one onset week changes, or a user is missing
- `uv run ruff check src/ tests/` passes, `OMP_NUM_THREADS=1 uv run pytest -q -m "not data" tests/test_v3_generation.py tests/test_v3_rules.py tests/test_v3_dataset.py` passes, and it is committed

**Report,** at most 120 words: the commit, the old and the new expected value and how it was derived, raw output of the checks above, other places you found.
