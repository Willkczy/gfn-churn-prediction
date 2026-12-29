Please recheck **your own findings** on the comparison code, and only those. The author has answered them.

First run `git switch --detach 7ed66f8` in your worktree (your files in `scratch/` stay). The fixes are `git diff d70870b 7ed66f8`. The commits between `a49c9ae` and `d70870b` belong to the data part and are not part of this.

"R1" is the review that ran `scratch/probe.py` and `scratch/more.py`, "R2" the one with `scratch/repro.py`.

| Finding | From | The author's answer |
|---|---|---|
| The training build, or the same population twice, is scored as new populations | R1 | Fixed in `33af59c`: the frozen file holds a fingerprint of the training data (sessions per user and week); `score` compares it with each population, and the populations with each other |
| A frozen file with fewer seeds or without checksums is accepted; `--data-dir` of the report is not compared with the training data | R1, R2 | Fixed in `33af59c`: all seeds and checksums are required, the report needs the training data |
| Two runs at the same time | R1 | Fixed in `29d58ea`: `train` and `score` lock their folder; the lock ends with the process |
| An interrupted save leaves a run that can neither be finished nor repeated | R1, R2 | Fixed in `29d58ea`: everything is computed first, saved in a hidden folder, then moved. An interrupted step can be started again |
| The report accepts raw data of other users | R1, R2 | Fixed in `7ed66f8`: the labels, and for v3 the activity in weeks 7–8, are counted again from the raw sessions |
| A v3 build is trained or scored under the label of v2.1 | R1, R2 | Fixed in `33af59c`: refused |
| The v2.1 report can replace the saved results with other populations | R1, R2 | Fixed in `7ed66f8`: only 1001 and 1002 |
| The default number of resamples is logged | R1 | Fixed in `7ed66f8` |
| No test fails without the check for v3 data in `train` and `score` | R2 | Fixed in `33af59c`: tests through the command line |
| Two assertions that cannot fail or repeat the code | R2 | Fixed in `7ed66f8` |

Accepted by the coordinator as they are: "once" holds for each output folder, because `--output-dir` exists to repeat a finished run; `search_weight` stops, before anything is saved, if no weight reaches precision 0.75; an edited weight in the frozen file is protected by git; scoring again after a failure *before* the first save.
Limits the author names: a population made with a forbidden seed under another folder name is noticed only if it is the training data; an exchanged `users.parquet` alone is not noticed.

**For each of your findings:** fixed, not fixed, or the author's answer accepted. Run your reproduction again, adapted where the new checks need it, and try at least one variation that the author may not have thought of. Above all: can a **correct** run now be refused or lose files, for example after an interruption at a bad moment (between two moves, or before the frozen file is in place)? New findings only if the fix caused them.

The rules of your first task still hold: read only, small made-up data, scripts and `--output-dir` in `scratch/`, nothing written to `models/` or `docs/`, no populations with 1001 or 1002, no sessions with seed 42 for the real users table, do not read `log.md` or `workers/`. Another reviewer uses the machine at the same time.

**Report,** at most 250 words, plus reproductions for anything that is not fixed: one line for each finding with the verdict and the command that shows it. Write it to `scratch/recheck_1.md` and give the absolute path.
