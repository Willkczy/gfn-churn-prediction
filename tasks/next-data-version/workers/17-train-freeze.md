The coordinator repeated your checks on the build and counted R1 again: same numbers, all in their bands. So the models can be trained. Thank you for asking about the scale.

**Result needed:** the five models of the comparison, 20 seeds each, trained on `v3` and frozen in one commit.

**Read first:** "Comparison" and "Seeds" in `tasks/next-data-version/spec.md`; the module text at the top of `src/models/comparison.py`.

**Do,** in the same worktree, with your build in `scratch/v3` (read-only):
1. Check that `scratch/v3/checksums.txt` still fits, that `git status` is clean, and that neither `models/comparison_v3_*` nor `docs/model_comparison_v3_frozen.json` exists. Write the SHA-256 of all files in `models/` and `docs/` to `scratch/evidence/`.
2. Train once, with the full log in `scratch/evidence/`:
   ```bash
   OMP_NUM_THREADS=1 uv run python -m src.models.comparison train --comparison v3 --data-dir scratch/v3
   ```
   It was estimated at a few minutes. If it stops for a technical reason, the same command may be given again; say so in the report. **Not** for a result you do not like: no other settings, no other seed, no second training.
3. Check the result:
   - the frozen file names data version `v3`, the 20 seeds 42 and 0–18, 34,009 train users, and an acceptance text that claims nothing about an AUC band yet
   - every file in its `sha256` list exists in `models/` and has that checksum; the list is complete (four models with 20 seeds, plus the scaler; the ensemble has only weights)
   - no file that existed before in `models/` or `docs/` has changed
   - a second `train` is refused
4. Commit only `docs/model_comparison_v3_frozen.json`: `feat(comparison): freeze the five models trained on v3`.

**Never open the test split of `v3`, never score test users, generate no population.** You do not get the test seeds; the owner picks them after your commit.

**You may write:** `models/comparison_v3_*` and `docs/model_comparison_v3_frozen.json` through the command above, and `scratch/`. No code changes.

**Stop and ask** if something in the frozen file does not fit the spec, or if the training stops with "No weight reaches precision".

**Report,** at most 250 words: the commit; number of files and SHA-256 of a list of all `models/comparison_v3_*` checksums, with the path of the list; for each model, mean, minimum and maximum over the 20 seeds of the measures on **val** that the frozen file holds, and the ensemble weights; timing; what you did not verify; what you noticed. Val scores are for information only: they decide nothing any more.
