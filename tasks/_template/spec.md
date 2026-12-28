# <Milestone>: spec

*Status: draft / approved by the owner on YYYY-MM-DD (set before the approval commit, not changed after it)*

## Goal
<What is true afterwards that is not true now, and why it matters. Two or three sentences.>

## In scope
1. <change, with the document section that describes the problem>

## Out of scope
- <what a worker might be tempted to do as well>

## Decisions already made
| Decision | By | Date |
|---|---|---|
| | owner | |

## Details that change the result
<Everything a worker would otherwise have to guess: defaults for users without data, boundaries, rounding, names of new
columns, the new `data_version`.>

## Files
| Area | May change | Must not change |
|---|---|---|
| | | `src/models/evaluate.py`, `src/dataset/validate.py` (unless listed on the left) |

## Risks
- <what could make the result wrong without anyone noticing, and which check would catch it>
