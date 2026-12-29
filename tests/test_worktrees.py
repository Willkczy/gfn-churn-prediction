"""The worktree cleanup, on throwaway repositories. Orca is replaced by a stand-in."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.tools import worktrees
from src.tools.worktrees import Repo, ToolError


def sh(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


class FakeOrca:
    """Answers like Orca 2026-12: `rm` moves the worktree away first and then deletes it."""

    def __init__(self, main: Path) -> None:
        self.main = main
        self.unknown: set[str] = set()
        self.agents: dict[str, str] = {}
        self.pages: list[list[dict]] = [[]]
        self.scope = "all"
        self.truncated = False
        self.removed: list[str] = []
        self.refuse = False
        self.before_listing = lambda: None

    def __call__(self, *args: str) -> dict:
        if args[:2] == ("worktree", "ps"):
            self.before_listing()
            blocks = sh(self.main, "worktree", "list", "--porcelain").split("\n\n")
            paths = [Path(b.splitlines()[0].removeprefix("worktree ")) for b in blocks]
            rows = [
                {
                    "path": str(p),
                    "agents": [{"agentType": "claude", "state": self.agents.get(p.name, "done")}],
                }
                for p in paths
                if p.name not in self.unknown
            ]
            return {"worktrees": rows, "truncated": self.truncated}
        if args[:2] == ("orchestration", "worker-list"):
            number = int(args[args.index("--cursor") + 1]) if "--cursor" in args else 0
            more = str(number + 1) if number + 1 < len(self.pages) else None
            return {
                "workers": self.pages[number],
                "scope": {"source": self.scope},
                "nextCursor": more,
            }
        assert args[:3] == ("worktree", "rm", "--worktree")
        assert "--force" not in args
        path = Path(args[3].removeprefix("path:"))
        if self.refuse:
            raise ToolError("orca worktree rm: refused")
        trash = path.parent / f".orca-trash-{path.name}"
        path.rename(trash)
        sh(self.main, "worktree", "prune")
        try:
            shutil.rmtree(trash)
        except PermissionError as exc:
            raise ToolError(f"orca worktree rm: {exc.filename} could not be deleted") from exc
        self.removed.append(path.name)
        return {"removed": True}


@pytest.fixture
def main(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    sh(main, "init", "-q", "-b", "develop")
    sh(main, "config", "user.email", "test@example.com")
    sh(main, "config", "user.name", "Test")
    (main / ".gitignore").write_text("scratch/\ndata/\n.venv/\n")
    (main / "code.py").write_text("x = 1\n")
    sh(main, "add", ".")
    sh(main, "commit", "-qm", "start")
    return main


@pytest.fixture
def orca(main, monkeypatch):
    fake = FakeOrca(main)
    monkeypatch.setattr(worktrees, "orca", fake)
    return fake


@pytest.fixture
def add(main, tmp_path, orca):
    """Make a linked worktree, with ignored files if given."""

    def make(name: str, files: dict[str, str] | None = None, at: Path | None = None) -> Path:
        path = (at or tmp_path / "linked") / name
        sh(main, "worktree", "add", "-q", "-b", name, str(path))
        for rel, text in (files or {}).items():
            write(path / rel, text)
        return path

    return make


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def commit(path: Path, name: str = "new.py") -> None:
    write(path / name, "y = 2\n")
    sh(path, "add", name)
    sh(path, "commit", "-qm", name)


def reasons(main: Path, name: str, **kwargs) -> str:
    repo = Repo(main)
    return "; ".join(repo.inspect(repo.find(name), worktrees.read_orca()).blockers(**kwargs))


def only_here(main: Path, name: str) -> set[str]:
    repo = Repo(main)
    return {f.rel for f in repo.inspect(repo.find(name), worktrees.read_orca()).only_here}


# --- what blocks a removal ------------------------------------------------------------------


def test_a_merged_clean_worktree_is_removed_and_its_branch_stays(main, add, orca):
    path = add("done")
    assert worktrees.remove(Repo(main), ["done"]) == 0
    assert orca.removed == ["done"]
    assert not path.exists()
    assert "done" in sh(main, "branch", "--list", "done")


@pytest.mark.parametrize("change", ["modified", "untracked", "staged"])
def test_uncommitted_changes_block(main, add, change):
    path = add("dirty")
    write(path / ("code.py" if change == "modified" else "other.py"), "z = 3\n")
    if change == "staged":
        sh(path, "add", "other.py")
    assert "1 changes are not committed" in reasons(main, "dirty")


def test_untracked_files_block_also_when_git_is_told_to_hide_them(main, add):
    path = add("dirty")
    sh(main, "config", "status.showUntrackedFiles", "no")
    write(path / "other.py", "z = 3\n")
    assert "not committed" in reasons(main, "dirty")


def test_unmerged_work_blocks_unless_it_is_abandoned_on_a_branch(main, add):
    commit(add("open"))
    assert "open is not merged" in reasons(main, "open")
    assert reasons(main, "open", allow_unmerged=True) == ""
    sh(main, "merge", "-q", "open")
    assert reasons(main, "open") == ""


def test_commits_on_no_branch_block_always(main, add):
    path = add("loose")
    sh(path, "switch", "-q", "--detach")
    assert reasons(main, "loose") == ""
    commit(path)
    assert "on no branch" in reasons(main, "loose", allow_unmerged=True)
    sh(path, "branch", "saved")
    assert reasons(main, "loose", allow_unmerged=True) == ""


@pytest.mark.parametrize("state", ["working", "blocked", "a state we do not know"])
def test_an_agent_that_is_not_idle_blocks(main, add, orca, state):
    add("used")
    orca.agents["used"] = state
    assert f"claude is {state}" in reasons(main, "used")


def test_a_worker_with_an_open_task_blocks_also_on_a_later_page(main, add, orca):
    path = add("asked")
    worker = {"taskId": "task_1", "workspace": f"repo::{path}", "outcome": "in_progress"}
    settled = {"taskId": "task_0", "workspace": f"repo::{path}", "state": "succeeded"}
    orca.pages = [[settled]]
    assert reasons(main, "asked") == ""
    orca.pages = [[settled], [worker]]
    assert "task_1 is not finished" in reasons(main, "asked")


def test_a_worktree_orca_does_not_know_blocks(main, add, orca):
    add("by-hand")
    orca.unknown = {"by-hand"}
    assert "Orca does not know this worktree" in reasons(main, "by-hand")


def test_without_an_answer_from_orca_list_works_and_remove_does_not(
    main, add, monkeypatch, capsys
):
    path = add("done")

    def silent(*args):
        raise ToolError("no answer")

    monkeypatch.setattr(worktrees, "orca", silent)
    assert worktrees.show(Repo(main)) == 0
    out = capsys.readouterr().out
    assert "Agents are not checked" in out and "KEEP       done" in out
    with pytest.raises(ToolError):
        worktrees.remove(Repo(main), ["done"], discard=True)
    assert path.exists()


def test_a_list_of_agents_that_is_cut_off_is_an_error(orca):
    orca.truncated = True
    with pytest.raises(ToolError, match="cut off"):
        worktrees.read_orca()


def test_locked_current_and_surrounding_worktrees_block(main, add, monkeypatch):
    path = add("outer")
    add("inner", at=path / "scratch")
    assert "another worktree lies inside" in reasons(main, "outer")
    sh(main, "worktree", "lock", str(path / "scratch" / "inner"))
    assert "locked" in reasons(main, "inner")
    monkeypatch.chdir(path / "scratch" / "inner")
    assert "runs inside it" in reasons(main, "inner")


def test_the_main_checkout_and_unknown_names_are_refused(main, add):
    add("one")
    for name, message in ((str(main), "main checkout"), ("main", "main checkout"), ("two", "no")):
        with pytest.raises(ToolError, match=message):
            worktrees.remove(Repo(main), [name], discard=True)


def test_one_blocked_worktree_stops_all(main, add, orca, capsys):
    add("good")
    commit(add("bad"))
    assert worktrees.remove(Repo(main), ["good", "bad"]) == 1
    assert orca.removed == []
    assert "Nothing was removed" in capsys.readouterr().out


# --- files that exist only there ------------------------------------------------------------


def test_files_are_compared_by_content_not_by_name(main, add):
    write(main / "scratch/kept/copy.txt", "same")
    write(main / "scratch/report.md", "old text")
    add("w", {"scratch/a.txt": "same", "scratch/report.md": "new text", "data/b.txt": "longer!"})
    assert only_here(main, "w") == {"scratch/report.md", "data/b.txt"}


def test_tracked_files_and_caches_do_not_count(main, add):
    add("w", {".venv/lib/a.py": "a", "scratch/__pycache__/b.pyc": "b", "scratch/.DS_Store": "c"})
    write(main / "code.py", "x = 'changed in the main checkout'\n")
    assert only_here(main, "w") == set()


def test_a_worktree_inside_the_main_checkout_is_not_compared_with_itself(main, add):
    add("nested", {"scratch/result.txt": "only one"}, at=main / "scratch")
    assert only_here(main, "nested") == {"scratch/result.txt"}


def test_a_link_in_the_main_checkout_is_not_a_copy(main, add):
    path = add("w", {"scratch/result.txt": "only one"})
    (main / "scratch").mkdir()
    (main / "scratch/link.txt").symlink_to(path / "scratch/result.txt")
    assert only_here(main, "w") == {"scratch/result.txt"}


def test_a_repository_inside_scratch_counts(main, add):
    path = add("w")
    (path / "scratch/clone").mkdir(parents=True)
    sh(path / "scratch/clone", "init", "-q")
    write(path / "scratch/clone/notes.txt", "only one")
    assert "scratch/clone/notes.txt" in only_here(main, "w")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read every folder")
def test_a_folder_that_cannot_be_read_is_an_error(main, add):
    path = add("w", {"scratch/secret/result.txt": "only one"})
    os.chmod(path / "scratch/secret", 0)
    try:
        with pytest.raises(ToolError, match="cannot read"):
            only_here(main, "w")
    finally:
        os.chmod(path / "scratch/secret", 0o755)


def test_files_that_are_only_there_stop_the_removal_and_are_named(main, add, orca, capsys):
    path = add("w", {"scratch/result.txt": "only one"})
    assert worktrees.remove(Repo(main), ["w"]) == 1
    assert "scratch/result.txt" in capsys.readouterr().out
    assert (path / "scratch/result.txt").exists() and orca.removed == []


def test_discard_removes_them(main, add, orca):
    add("w", {"scratch/result.txt": "only one"})
    assert worktrees.remove(Repo(main), ["w"], discard=True) == 0
    assert orca.removed == ["w"]


def test_backup_copies_them_first(main, add, orca):
    add("w", {"scratch/deep/result.txt": "only one"})
    backup = main / "scratch/kept"
    assert worktrees.remove(Repo(main), ["w"], backup_to=backup) == 0
    assert (backup / "w/scratch/deep/result.txt").read_text() == "only one"
    assert orca.removed == ["w"]


def test_a_backup_of_some_files_needs_a_word_about_the_rest(main, add, orca):
    add("w", {"scratch/report.md": "words", "scratch/tmp/big.bin": "bytes"})
    backup = main / "scratch/kept"
    options = {"backup_to": backup, "match": ["scratch/*.md"]}
    assert worktrees.remove(Repo(main), ["w"], **options) == 1
    assert not backup.exists() and orca.removed == []
    assert worktrees.remove(Repo(main), ["w"], **options, discard=True) == 0
    assert [p.name for p in backup.rglob("*") if p.is_file()] == ["report.md"]


def test_a_backup_never_replaces_other_content(main, add, orca):
    add("w", {"scratch/report.md": "new"})
    old = write(main / "scratch/kept/w/scratch/report.md", "old")
    with pytest.raises(ToolError, match="other content"):
        worktrees.remove(Repo(main), ["w"], backup_to=main / "scratch/kept")
    assert old.read_text() == "old" and orca.removed == []


def test_a_backup_inside_a_worktree_is_refused(main, add):
    path = add("w", {"scratch/report.md": "new"})
    with pytest.raises(ToolError, match="would disappear"):
        worktrees.remove(Repo(main), ["w"], backup_to=path / "scratch/kept")


# --- the removal itself ---------------------------------------------------------------------


def test_work_that_starts_during_the_run_stops_it(main, add, orca):
    path = add("w", {"scratch/result.txt": "only one"})
    calls = []

    def second_time_there_is_a_new_file():
        calls.append(1)
        if len(calls) == 2:
            write(path / "scratch/late.txt", "written after the check")

    orca.before_listing = second_time_there_is_a_new_file
    with pytest.raises(ToolError, match="new files appeared"):
        worktrees.remove(Repo(main), ["w"], discard=True)
    assert path.exists() and orca.removed == []


def make_read_only(folder: Path) -> Path:
    os.chmod(folder, 0o555)
    return folder


@pytest.mark.skipif(os.geteuid() == 0, reason="root can delete from read-only folders")
def test_read_only_folders_do_not_stop_it_halfway(main, add, orca):
    path = add("build", {"scratch/v3/raw/users.txt": "rows"})
    make_read_only(path / "scratch/v3/raw")
    assert worktrees.remove(Repo(main), ["build"], discard=True) == 0
    assert orca.removed == ["build"]
    assert list(path.parent.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can delete from read-only folders")
def test_the_stand_in_fails_on_read_only_folders_as_orca_does(main, add, orca, monkeypatch):
    path = add("build", {"scratch/v3/raw/users.txt": "rows"})
    make_read_only(path / "scratch/v3/raw")
    monkeypatch.setattr(worktrees, "make_folders_writable", lambda root: [])
    trash = path.parent / ".orca-trash-build"
    try:
        with pytest.raises(ToolError, match="Left behind: .*orca-trash-build"):
            worktrees.remove(Repo(main), ["build"], discard=True)
    finally:
        os.chmod(trash / "scratch/v3/raw", 0o755)


def test_a_refusal_puts_the_folder_modes_back(main, add, orca):
    path = add("build", {"scratch/v3/users.txt": "rows"})
    folder = make_read_only(path / "scratch/v3")
    orca.refuse = True
    try:
        with pytest.raises(ToolError, match="refused"):
            worktrees.remove(Repo(main), ["build"], discard=True)
        assert folder.stat().st_mode & 0o777 == 0o555
    finally:
        os.chmod(folder, 0o755)


# --- command line ---------------------------------------------------------------------------


def test_list_sorts_out_what_to_do(main, add, capsys, monkeypatch):
    monkeypatch.setattr(worktrees, "REPO_ROOT", main)
    add("clean")
    add("results", {"scratch/result.txt": "only one"})
    commit(add("open"))
    assert worktrees.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "REMOVABLE  clean" in out and "DECIDE     results" in out and "KEEP       open" in out
    assert "scratch/result.txt: 1 file (0.0 KB)" in out


def test_list_says_when_other_runs_were_not_checked(main, add, orca, capsys):
    add("clean")
    orca.scope = "bound"
    worktrees.show(Repo(main))
    assert "Tasks of other Orca Runs are not checked" in capsys.readouterr().out


def test_an_error_is_exit_code_2_and_nothing_is_removed(main, add, orca, capsys, monkeypatch):
    monkeypatch.setattr(worktrees, "REPO_ROOT", main)
    add("one")
    assert worktrees.main(["remove", "one", "two"]) == 2
    assert "no worktree is called two" in capsys.readouterr().err
    assert orca.removed == []


def test_match_without_a_backup_folder_is_a_usage_error():
    with pytest.raises(SystemExit):
        worktrees.main(["remove", "one", "--match", "*.md"])
