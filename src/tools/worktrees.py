"""List the linked worktrees of this repository and remove the finished ones safely.

    uv run python -m src.tools.worktrees list
    uv run python -m src.tools.worktrees remove NAME [NAME ...]

`git worktree remove` and `orca worktree rm` say nothing about ignored files, and here those are
the results: `data/`, `models/`, `scratch/`. `remove` therefore stops when a worktree holds a file
whose content is nowhere in the main checkout, until the caller says what to do with it
(`--backup-to`, `--discard`). It also stops while an agent works there, and when changes or commits
would be lost. If it cannot find something out, it stops too.
"""

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from src.paths import REPO_ROOT

# Made again by the tools that own them, so never worth a question.
CACHES = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}
JUNK_FILES = {".DS_Store"}
# Orca's names for an agent that waits at its prompt. Any other state counts as working.
IDLE_STATES = {"done", "idle"}


class ToolError(Exception):
    """Something could not be found out or done. Nothing may be removed on a guess."""


# --- git and Orca ---------------------------------------------------------------------------


def git(cwd: Path, *args: str, ok_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    result = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True)
    if result.returncode not in ok_codes:
        raise ToolError(f"git {' '.join(args)}: {os.fsdecode(result.stderr).strip()}")
    return result


def git_text(cwd: Path, *args: str) -> str:
    return os.fsdecode(git(cwd, *args).stdout).strip()


def orca(*args: str) -> dict:
    """Run one Orca command on this machine and return its `result`."""
    command = ["orca", *args, "--environment", "local", "--json"]
    try:
        done = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise ToolError("the `orca` command is not installed") from exc
    try:
        answer = json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        text = (done.stderr or done.stdout).strip()
        raise ToolError(f"orca {' '.join(args[:2])}: {text or 'no answer'}") from exc
    if done.returncode != 0 or not answer.get("ok"):
        message = (answer.get("error") or {}).get("message", "failed without a message")
        raise ToolError(f"orca {' '.join(args[:2])}: {message}")
    return answer["result"]


@dataclass
class OrcaState:
    """Which worktrees Orca knows, and why each of them is in use."""

    known: set[Path]
    busy: dict[Path, list[str]]
    all_runs: bool


def read_orca() -> OrcaState:
    listing = orca("worktree", "ps", "--limit", "1000")
    if listing["truncated"]:
        raise ToolError("orca worktree ps: the list is cut off, so agents could be missing")
    known, busy = set(), defaultdict(list)
    for row in listing["worktrees"]:
        path = Path(row["path"]).resolve()
        known.add(path)
        for agent in row["agents"]:
            if agent["state"] not in IDLE_STATES:
                busy[path].append(f"{agent.get('agentType', 'agent')} is {agent['state']}")

    # A worker that waits for an answer sits at its prompt, but its task is not finished.
    all_runs, cursor = True, None
    while True:
        page = orca(
            "orchestration", "worker-list", "--limit", "100", *(["--cursor", cursor] if cursor else [])
        )
        all_runs = all_runs and page["scope"]["source"] == "all"
        for worker in page["workers"]:
            if worker.get("outcome") == "in_progress" and "::" in worker.get("workspace", ""):
                path = Path(worker["workspace"].split("::", 1)[1]).resolve()
                busy[path].append(f"{worker['taskId']} is not finished")
        cursor = page.get("nextCursor")
        if not cursor:
            return OrcaState(known, dict(busy), all_runs)


# --- files ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class File:
    path: Path
    rel: str
    size: int
    mtime_ns: int


def _raise(error: OSError) -> None:
    raise ToolError(f"cannot read {error.filename}: {error.strerror}")


def walk(root: Path, skip: frozenset[Path] = frozenset()) -> list[File]:
    """Regular files under `root` without caches, Git's own files and the folders in `skip`.

    Links are not followed. A folder that cannot be read is an error: it may hold results.
    """
    files = []
    for folder, dirs, names in os.walk(root, onerror=_raise):
        here = Path(folder)
        if here == root:
            dirs[:] = [d for d in dirs if d != ".git"]
            names = [n for n in names if n != ".git"]
        dirs[:] = [d for d in dirs if d not in CACHES and here / d not in skip]
        for name in names:
            if name in JUNK_FILES:
                continue
            path = here / name
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                rel = path.relative_to(root).as_posix()
                files.append(File(path, rel, info.st_size, info.st_mtime_ns))
    return files


class Digests:
    """SHA-256 of files, each calculated once as long as size and time stay the same."""

    def __init__(self) -> None:
        self._known: dict[File, str] = {}

    @staticmethod
    def of(path: Path) -> str:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    def many(self, files: list[File]) -> dict[File, str]:
        new = [f for f in files if f not in self._known]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self._known.update(zip(new, pool.map(lambda f: self.of(f.path), new), strict=True))
        return {f: self._known[f] for f in files}


def find_only_here(
    worktree: Path, main: Path, others: frozenset[Path], digests: Digests
) -> list[File]:
    """Files Git does not track whose content is nowhere in the main checkout, under any name.

    `others` are the linked worktrees. One can lie inside the main checkout, and then its files
    would be compared with themselves.
    """
    tracked = {os.fsdecode(p) for p in git(worktree, "ls-files", "-z").stdout.split(b"\0") if p}
    mine = [f for f in walk(worktree) if f.rel not in tracked]
    sizes = {f.size for f in mine}
    in_main = [f for f in walk(main, skip=others) if f.size in sizes]
    main_sizes = {f.size for f in in_main}
    content = set(digests.many(in_main).values())
    hashed = digests.many([f for f in mine if f.size in main_sizes])
    return [f for f in mine if f not in hashed or hashed[f] not in content]


# --- one worktree ---------------------------------------------------------------------------


@dataclass
class Report:
    path: Path
    branch: str
    merged_into: str | None
    commits_kept: bool
    changes: int
    orca_known: bool | None
    busy: list[str]
    only_here: list[File] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name

    def blockers(self, allow_unmerged: bool = False) -> list[str]:
        """Reasons not to remove it. Files that are only here are a separate question."""
        reasons = list(self.problems)
        if self.busy:
            reasons.append("in use: " + ", ".join(self.busy))
        if self.orca_known is None:
            reasons.append("Orca does not answer, so it is not known whether an agent works here")
        elif not self.orca_known:
            reasons.append(
                "Orca does not know this worktree, so it is not known whether someone works here. "
                "If nobody does: git worktree remove"
            )
        if self.changes:
            reasons.append(f"{self.changes} changes are not committed")
        if self.merged_into is None:
            if not self.commits_kept:
                reasons.append("its commits are on no branch and would be lost: git branch first")
            elif not allow_unmerged:
                reasons.append(f"{self.branch} is not merged (--allow-unmerged keeps the branch)")
        return reasons


@dataclass(frozen=True)
class Linked:
    path: Path
    branch: str | None
    locked: bool


class Repo:
    def __init__(self, start: Path, targets: list[str] | None = None) -> None:
        entries = []
        for block in git_text(start, "worktree", "list", "--porcelain").split("\n\n"):
            fields = dict(line.partition(" ")[::2] for line in block.splitlines())
            branch = fields.get("branch")
            entries.append(
                Linked(
                    Path(fields["worktree"]).resolve(),
                    branch.removeprefix("refs/heads/") if branch else None,
                    "locked" in fields,
                )
            )
        # Git lists the main checkout first.
        self.main, self.linked = entries[0], entries[1:]
        self.paths = frozenset(w.path for w in self.linked)
        self.digests = Digests()
        self.targets = targets or self._default_targets()

    def _default_targets(self) -> list[str]:
        names = [self.main.branch, "origin/develop", "develop"]
        return [n for n in dict.fromkeys(names) if n and self._exists(n)]

    def _exists(self, ref: str) -> bool:
        args = ("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        return git(self.main.path, *args, ok_codes=(0, 1)).returncode == 0

    def find(self, name: str) -> Linked:
        if name == self.main.path.name or Path(name).resolve() == self.main.path:
            raise ToolError(f"{name} is the main checkout, it is never removed")
        found = [w for w in self.linked if name == w.path.name or Path(name).resolve() == w.path]
        if len(found) != 1:
            what = "no worktree" if not found else "more than one worktree"
            raise ToolError(f"{what} is called {name}; see `list`, or give the whole path")
        return found[0]

    def inspect(self, worktree: Linked, orca_state: OrcaState | None) -> Report:
        path = worktree.path
        known = None if orca_state is None else path in orca_state.known
        busy = [] if orca_state is None else orca_state.busy.get(path, [])
        if not path.is_dir():
            gone = "the folder is gone: git worktree prune"
            return Report(path, worktree.branch or "-", None, True, 0, known, busy, [], [gone])

        head = git_text(path, "rev-parse", "HEAD")
        merged = next(
            (
                target
                for target in self.targets
                if git(
                    path, "merge-base", "--is-ancestor", head, target, ok_codes=(0, 1)
                ).returncode
                == 0
            ),
            None,
        )
        kept = bool(git_text(path, "for-each-ref", "--count=1", "--contains", head))
        status = git(path, "status", "--porcelain", "--untracked-files=all").stdout
        problems = []
        if worktree.locked:
            problems.append("it is locked: git worktree unlock")
        if Path.cwd().resolve().is_relative_to(path):
            problems.append("this command runs inside it")
        if any(other != path and other.is_relative_to(path) for other in self.paths):
            problems.append("another worktree lies inside it")
        return Report(
            path=path,
            branch=worktree.branch or f"detached {head[:7]}",
            merged_into=merged,
            commits_kept=kept,
            changes=len(status.splitlines()),
            orca_known=known,
            busy=busy,
            only_here=find_only_here(path, self.main.path, self.paths, self.digests),
            problems=problems,
        )


# --- removing -------------------------------------------------------------------------------


def back_up(files: list[File], target: Path) -> None:
    """Copy and compare. A file that is already there with other content is never replaced."""
    for file in files:
        copy = target / file.rel
        if copy.exists() or copy.is_symlink():
            if not copy.is_file() or Digests.of(copy) != Digests.of(file.path):
                raise ToolError(f"{copy} already exists with other content")
            continue
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file.path, copy)
        if Digests.of(copy) != Digests.of(file.path):
            raise ToolError(f"{copy} is not equal to the original")


def make_folders_writable(root: Path) -> list[tuple[Path, int]]:
    """Give the owner back the right to delete, and return the old modes.

    Workers make finished builds read-only. Orca then stops halfway, after it has already moved the
    worktree away. Only folders are changed: a file can share its inode with uv's cache.
    """
    old = []
    for folder, _, _ in os.walk(root, onerror=_raise):
        mode = stat.S_IMODE(os.lstat(folder).st_mode)
        if mode & stat.S_IRWXU != stat.S_IRWXU:
            old.append((Path(folder), mode))
            os.chmod(folder, mode | stat.S_IRWXU)
    return old


def delete(path: Path) -> None:
    """Remove one checked worktree through Orca, which also closes its idle agents."""
    before = set(path.parent.iterdir())
    modes = make_folders_writable(path)
    try:
        orca("worktree", "rm", "--worktree", f"path:{path}")
    except ToolError as exc:
        for folder, mode in reversed(modes):
            if folder.is_dir():
                os.chmod(folder, mode)
        left = sorted(str(p) for p in set(path.parent.iterdir()) - before)
        hint = f". Left behind: {', '.join(left)}" if left else ""
        raise ToolError(f"{path.name} was not removed completely: {exc}{hint}") from exc
    if path.exists():
        raise ToolError(f"Orca reports {path.name} as removed, but the folder is still there")


def remove(
    repo: Repo,
    names: list[str],
    backup_to: Path | None = None,
    match: list[str] | None = None,
    discard: bool = False,
    allow_unmerged: bool = False,
) -> int:
    worktrees = list(dict.fromkeys(repo.find(name) for name in names))
    if backup_to is not None:
        backup_to = backup_to.resolve()
        if any(backup_to.is_relative_to(path) for path in repo.paths):
            raise ToolError(f"{backup_to} is inside a worktree and would disappear with it")

    def split(files: list[File]) -> tuple[list[File], list[File]]:
        """Files to copy, and files that would be deleted for good."""
        if backup_to is None:
            return [], files
        copy = [f for f in files if not match or any(fnmatch.fnmatch(f.rel, m) for m in match)]
        return copy, [f for f in files if f not in set(copy)]

    # All of them are checked before the first one is touched.
    state = read_orca()
    reports = [repo.inspect(worktree, state) for worktree in worktrees]
    stopped = False
    for report in reports:
        reasons = report.blockers(allow_unmerged)
        lost = split(report.only_here)[1]
        if lost and not discard:
            reasons.append(f"only here: {describe(lost)}. Use --backup-to DIR or --discard")
        if reasons:
            stopped = True
            print(f"{report.name}: not removed")
            for reason in reasons:
                print(f"  - {reason}")
            for line in summarize(lost) if not discard else []:
                print(f"      {line}")
    if stopped:
        print("Nothing was removed.")
        return 1

    for worktree, report in zip(worktrees, reports, strict=True):
        copy, lost = split(report.only_here)
        if copy:
            back_up(copy, backup_to / report.name)
            print(f"{report.name}: {describe(copy)} copied to {backup_to / report.name}")
        # The first check and the copy take time, and an agent may have started since.
        again = repo.inspect(worktree, read_orca())
        reasons = again.blockers(allow_unmerged)
        if set(again.only_here) - set(report.only_here):
            reasons.append("new files appeared since the check")
        if reasons:
            raise ToolError(f"{report.name} changed during the run: {'; '.join(reasons)}")
        delete(report.path)
        print(f"{report.name}: removed" + (f", {describe(lost)} discarded" if lost else ""))
    print("Branches are kept.")
    return 0


# --- output ---------------------------------------------------------------------------------


def describe(files: list[File]) -> str:
    noun = "file" if len(files) == 1 else "files"
    size = sum(f.size for f in files)
    text = f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.1f} KB"
    return f"{len(files)} {noun} ({text})"


def summarize(files: list[File], limit: int = 12) -> list[str]:
    """One line for each entry two levels deep, the largest first."""
    groups = defaultdict(list)
    for file in files:
        groups["/".join(file.rel.split("/")[:2])].append(file)
    ordered = sorted(groups.items(), key=lambda g: -sum(f.size for f in g[1]))
    lines = [f"{name}: {describe(group)}" for name, group in ordered[:limit]]
    if len(ordered) > limit:
        rest = [f for _, group in ordered[limit:] for f in group]
        lines.append(f"and {len(ordered) - limit} more: {describe(rest)}")
    return lines


def show(repo: Repo, all_files: bool = False) -> int:
    if not repo.linked:
        print("There are no linked worktrees.")
        return 0
    try:
        state = read_orca()
    except ToolError as exc:
        state = None
        print(f"Agents are not checked: {exc}\n")
    print(f"Compared with {repo.main.path}, merged into one of: {', '.join(repo.targets)}\n")
    for worktree in repo.linked:
        report = repo.inspect(worktree, state)
        reasons = report.blockers()
        if reasons:
            verdict = "KEEP"
        else:
            verdict = "DECIDE" if report.only_here else "REMOVABLE"
        merged = f"merged into {report.merged_into}" if report.merged_into else "not merged"
        print(f"{verdict:<10} {report.name}  [{report.branch}, {merged}]")
        for reason in reasons:
            print(f"  - {reason}")
        if report.only_here:
            print(f"  - only here: {describe(report.only_here)}")
            for line in [f.rel for f in report.only_here] if all_files else summarize(report.only_here):
                print(f"      {line}")
    if state is not None and not state.all_runs:
        print("\nTasks of other Orca Runs are not checked, only whether their agents are working.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.tools.worktrees",
        description="List linked worktrees and remove finished ones without losing results.",
    )
    parser.add_argument(
        "--merged-into",
        action="append",
        metavar="REF",
        help="where the work must have arrived; can be repeated "
        "(default: the branch of the main checkout, origin/develop, develop)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    lister = commands.add_parser("list", help="show every worktree; changes nothing")
    lister.add_argument("--files", action="store_true", help="name every file that is only there")
    remover = commands.add_parser("remove", help="remove the named worktrees, all or none")
    remover.add_argument("names", nargs="+", metavar="NAME")
    remover.add_argument(
        "--backup-to", type=Path, metavar="DIR", help="first copy the files that are only there"
    )
    remover.add_argument(
        "--match",
        action="append",
        metavar="GLOB",
        help="copy only these, such as 'scratch/*.md'; the rest needs --discard",
    )
    remover.add_argument(
        "--discard", action="store_true", help="delete for good what is not backed up"
    )
    remover.add_argument(
        "--allow-unmerged", action="store_true", help="for abandoned work; its branch is kept"
    )
    args = parser.parse_args(argv)
    if args.command == "remove" and args.match and not args.backup_to:
        parser.error("--match needs --backup-to")
    try:
        repo = Repo(REPO_ROOT, args.merged_into)
        if args.command == "list":
            return show(repo, args.files)
        return remove(
            repo, args.names, args.backup_to, args.match, args.discard, args.allow_unmerged
        )
    except ToolError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
