# CLAUDE.md

@AGENTS.md

## Claude only
- The rules above come from `AGENTS.md`, which Codex reads too. Change shared rules there, not here.
- **Main session (you talk with the owner):** read `STATUS.md` first. To run work with other agents, follow
  `agents/README.md`.
- **Worker (your prompt has a task spec):** the spec is your scope. Read the files it names and the "Required
  reading" in `AGENTS.md`, not the rest of the documentation.
- When the conversation is compacted, keep: the acceptance criteria, the owner's decisions, open findings, the Orca Run and
  Dispatch IDs of running workers, and the paths of result files. Drop command output and file contents.
- `.claude/` is not in git, so new worktrees do not have it. Shared prompts live in `agents/`.
