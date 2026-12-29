The owner decided on 2026-12-28 the point that was open in your last task, and changed the approved spec and C4 for it (commit `440bc92` on `feature/next-data-version`):

> The eight quality columns use only sessions with `end_time` < cutoff. A session that ends exactly at the cutoff does not count, because a session that starts at the cutoff may have ended it.

> C4: … null exactly where no session of that week ended before the cutoff

Before, it was ≤. The generator cuts a running session when the next one starts. So with ≤, a session that starts at 2024-02-26 00:00 turned a running session into an ended one, and changed a feature.

**Do:** continue on `Willkczy/v3-acceptance-tests-2`, on top of `8fad48c`, and adapt the acceptance tests:
- the reference calculation for C4 in `tests/test_v3_rules.py` (`ended`, about line 141) and its own test
- `ends_at_cutoff` in `tests/test_v3_features_spark.py` (about lines 382 and 452), and what the other window start (cutoff 2024-03-11) needs
- one new test by hand for the leak itself: the same session once cut to end exactly at the cutoff, once ending an hour later, once ending seconds after it; every feature of that user must be the same in all three
- every other place in your files where "ended by the cutoff" means ≤

Make nothing else stricter or weaker. If C3 as written in `acceptance.md` is not fully covered with the new rule, report it.

**You may edit** the five `tests/test_v3_*.py` files, nothing else.

**The implementer changes the code at the same time,** in another worktree, and will merge your commit. So commit as soon as the tests are right, and do not wait for the code.

**Done when:**
- the changed tests fail on the code of `8fad48c` for the right reason, by assertion. On the trial build `/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7` (read-only, built with the old rule) C4 fails; give the number of user-weeks. All other tests in these files still pass
- `uv run ruff check src/ tests/` passes and everything is committed
- of the Spark tests, run only those you changed or added, on small data. The implementer runs a large Spark job at the same time

**Report,** at most 150 words: the commit, what you changed, the raw output of the failing tests (longer output in `scratch/` with absolute paths), what you did not verify.
