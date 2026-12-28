# Task template: reviewer

For checks only. A reviewer is always a new worker, never the one that wrote the change, and at least one per milestone is
another model. Do not tell it what you expect or what the author thinks. Fill in `<…>` and pass the text below the line.

---

Try to refute this change. Assume it contains an error and look for it.

**Target:** the diff `git diff <base>...<branch>`.
**Measure it against:** `tasks/<milestone>/spec.md` and `tasks/<milestone>/acceptance.md`.
**Do not read** `tasks/<milestone>/log.md` or `tasks/<milestone>/workers/`. They contain the author's reasoning.

**Look for, in this order:**
1. Information from after the prediction cutoff in a feature. Also in columns that describe a whole session, in
   normalization over all users, and in anything fitted on val or test users.
2. `persona` or something derived from it among the features.
3. 0-indexed weeks, windows shifted by one, sessions at a boundary.
4. Users who fall out or get a wrong default: no sessions, no payments, one week only.
5. Tests that cannot fail, are skipped, or repeat the code they check.
6. Differences between the change and the spec, and edits outside the allowed files.
7. Statements stronger than the numbers, and anything under "Never claim" in `AGENTS.md`.

**You may** run anything and write throwaway scripts in `scratch/`. **Do not** edit project files, commit or push.

**Report** each finding as:
- `file:line` and one sentence on what is wrong
- a command or script that shows it, with expected and actual result
- severity: **blocking** (a wrong result or a broken rule), **important**, or **minor**

What you suspect but could not show goes into a separate list, "Suspicions". Leave out matters of style.
End with what you checked and what you did not. **Finding nothing is a valid result.** At most 400 words, plus
reproductions.

---

## Variants
- **Recheck (step 5).** Same reviewer, after `git switch --detach <fix-commit>`. Only its own findings: fixed, not fixed, or author's objection accepted. New findings only
  if the fix caused them.
- **Recompute (step 8).** Target: `<results file>`. Predictions and raw data are in `<absolute path in the primary
  checkout>`, read only. Compute every number again from them with your own code. Do not import `src/models/`, `src/evaluation/` or `src/dataset/`.
  Report each number as equal, different (both values), or not reproducible. Bootstrap ranges may differ by 0.004.
- **Claims (step 9).** Target: the text and its tables. Every number equals the results file. For every statement: which
  number supports it, and does that number carry it?
