"""Who is predicted in v3 (C5), `--split-from` and `GFN_DATA_DIR`, without a build.

The dataset pipeline runs on a small random population plus users at every boundary of the rule.
Its Spark input is replaced by a table with the right session counts and constants elsewhere.
"""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.dataset import pipeline
from src.dataset.aggregation import LSTM_FEATURE_COLS
from src.paths import REPO_ROOT
from tests.test_v3_rules import (
    CUTOFF,
    DATA_START,
    INCOMPLETE_BUILDS,
    SEED,
    SPLITS,
    collect_with_build,
    predicted_users,
    split_problems,
    split_users,
    users_with_session,
)

TWO_WEEKS = pd.Timedelta(weeks=2)

# The only sessions of a user: is the user predicted?
BOUNDARY_USERS = {
    "just_before": (["2024-02-11 23:59:59"], False),
    "first_moment": (["2024-02-12 00:00:00"], True),
    "last_moment": (["2024-02-25 23:59:59"], True),
    "at_the_cutoff": (["2024-02-26 00:00:00"], False),
    "around_the_window": (["2024-02-11 23:00:00", "2024-02-26 00:30:00"], False),
    "never_played": ([], False),
}


@pytest.fixture(scope="module")
def raw():
    """(users, sessions). Some users stop for good, so many of them drop out as churners."""
    rng = np.random.default_rng(SEED)
    ids = [f"U{i:06d}" for i in range(800)]
    rows = []
    for user in ids:
        last_day = 84 if rng.random() < 0.7 else rng.integers(1, 84)
        for day in rng.uniform(0, last_day, size=rng.poisson(last_day * rng.uniform(0.02, 0.5))):
            rows.append((user, (DATA_START + pd.Timedelta(days=day)).floor("s")))
    rows += [(u, pd.Timestamp(t)) for u, (starts, _) in BOUNDARY_USERS.items() for t in starts]
    users = pd.DataFrame({"user_id": [*ids, *BOUNDARY_USERS]})
    return users, pd.DataFrame(rows, columns=["user_id", "start_time"])


def _build(folder, raw, cutoff=CUTOFF, only=None):
    """Write the input of the pipeline for observation weeks that end at `cutoff`."""
    users, sessions = raw
    if only is not None:
        users = users[users["user_id"].isin(only)]
        sessions = sessions[sessions["user_id"].isin(only)]
    first = cutoff - 2 * TWO_WEEKS
    observed = sessions[(sessions["start_time"] >= first) & (sessions["start_time"] < cutoff)]
    week = (observed["start_time"] - first).dt.days // 7 + 1
    keys = pd.MultiIndex.from_product([users["user_id"], range(1, 5)],
                                      names=["user_id", "week_num"])
    count = observed.groupby(["user_id", week.rename("week_num")]).size().reindex(keys).fillna(0)
    weekly = pd.DataFrame(1.0, index=keys, columns=LSTM_FEATURE_COLS)
    weekly["weekly_session_count"] = count
    folder.mkdir()
    users.to_parquet(folder / "users.parquet", index=False)
    sessions.to_parquet(folder / "session_logs.parquet", index=False)
    weekly.reset_index().to_parquet(folder / "weekly_features.parquet", index=False)


def _run(folder, *options):
    pipeline.main(["--raw-dir", str(folder), "--processed-dir", str(folder), *options])


@pytest.fixture(scope="module")
def built(raw, tmp_path_factory):
    folder = tmp_path_factory.mktemp("v3") / "default"
    _build(folder, raw)
    _run(folder)
    return folder


# --- C5: predicted users -------------------------------------------------------------------

def test_c5_splits_hold_exactly_the_predicted_users(built, raw):
    expected = predicted_users(raw[1])
    assert 500 < len(expected) < len(raw[0]) - 100
    assert split_problems(split_users(built), expected) == {}


@pytest.mark.parametrize("user", BOUNDARY_USERS)
def test_c5_users_at_the_boundary(built, user):
    """The two predicted ones are in the files before v3 too, like everybody."""
    files = split_users(built)
    found = [user in [u for ids in files[fmt].values() for u in ids] for fmt in files]
    assert found == [BOUNDARY_USERS[user][1]] * 2


def test_c5_the_two_weeks_follow_the_window(raw, tmp_path):
    """Observation weeks 7-10: a session in weeks 9-10 counts, one in weeks 7-8 does not."""
    folder = tmp_path / "later"
    _build(folder, raw, cutoff=CUTOFF + TWO_WEEKS)
    _run(folder, "--obs-start-week", "7")
    expected = predicted_users(raw[1], cutoff=CUTOFF + TWO_WEEKS)
    assert split_problems(split_users(folder), expected) == {}


def test_c5_labels_and_shares_among_the_predicted_users(built, raw):
    predicted = predicted_users(raw[1])
    stayed = users_with_session(raw[1], CUTOFF, CUTOFF + TWO_WEEKS)
    n = {False: len(predicted - stayed), True: len(predicted & stayed)}
    assert min(n.values()) > 50
    for split, share in zip(SPLITS, (0.70, 0.15, 0.15), strict=True):
        churn = pd.read_parquet(built / f"xgboost_{split}.parquet")["churn"]
        assert (churn == ~churn.index.isin(stayed)).all()
        with np.load(built / f"lstm_{split}.npz", allow_pickle=True) as npz:
            assert (npz["y"] == ~np.isin(npz["user_ids"], list(stayed))).all()
        for active, total in n.items():
            assert (churn == (not active)).sum() == pytest.approx(share * total, abs=2)


def test_c5_dropped_users_and_churners_are_printed(raw, tmp_path, capsys):
    _build(tmp_path / "again", raw)
    before = (tmp_path / "again" / "weekly_features.parquet").read_bytes()
    _run(tmp_path / "again")
    printed = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", capsys.readouterr().out)}
    dropped = set(raw[0]["user_id"]) - predicted_users(raw[1])
    churners = dropped - users_with_session(raw[1], CUTOFF, CUTOFF + TWO_WEEKS)
    assert {len(dropped), len(churners)} <= printed
    # The weekly features keep everybody.
    assert (tmp_path / "again" / "weekly_features.parquet").read_bytes() == before


# --- --split-from --------------------------------------------------------------------------

def _save_split(folder, users):
    folder.mkdir()
    for s, ids in zip(SPLITS, np.array_split(np.array(sorted(users), dtype=object), 3)):
        np.savez(folder / f"lstm_{s}.npz", user_ids=ids)


@pytest.mark.parametrize("others", ["all_users", "one_missing"])
def test_split_from_with_other_users_is_refused(raw, tmp_path, others):
    """`all_users` is a dataset built before v3: it also splits users who are not predicted now."""
    predicted = predicted_users(raw[1])
    _save_split(tmp_path / "old",
                set(raw[0]["user_id"]) if others == "all_users" else sorted(predicted)[1:])
    _build(tmp_path / "new", raw)
    with pytest.raises((ValueError, SystemExit), match="users"):
        _run(tmp_path / "new", "--split-from", str(tmp_path / "old"))
    assert not list((tmp_path / "new").glob("lstm_*.npz"))


def test_split_from_with_the_predicted_users_is_accepted(raw, tmp_path):
    _save_split(tmp_path / "old", predicted_users(raw[1]))
    _build(tmp_path / "new", raw)
    try:
        _run(tmp_path / "new", "--split-from", str(tmp_path / "old"))
    except ValueError as exc:
        pytest.fail(f"refused although the predicted users are the same: {exc}")
    for s in SPLITS:
        with np.load(tmp_path / "old" / f"lstm_{s}.npz", allow_pickle=True) as npz:
            assert split_users(tmp_path / "new")["LSTM"][s] == list(npz["user_ids"])


# --- GFN_DATA_DIR --------------------------------------------------------------------------

def _paths(data_dir):
    """The folders of src/paths.py in a new process, with or without GFN_DATA_DIR."""
    env = {k: v for k, v in os.environ.items() if k != "GFN_DATA_DIR"}
    if data_dir is not None:
        env["GFN_DATA_DIR"] = str(data_dir)
    code = ("import json; from src import paths; print(json.dumps({n: str(getattr(paths, n)) "
            "for n in ('RAW_DIR', 'PROCESSED_DIR', 'MODELS_DIR', 'MLRUNS_DIR')}))")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, check=True,
                          capture_output=True, text=True)
    return json.loads(done.stdout)


def test_without_gfn_data_dir_nothing_changes():
    """Holds before v3 too."""
    assert _paths(None) == {
        "RAW_DIR": str(REPO_ROOT / "data" / "raw"),
        "PROCESSED_DIR": str(REPO_ROOT / "data" / "processed"),
        "MODELS_DIR": str(REPO_ROOT / "models"), "MLRUNS_DIR": str(REPO_ROOT / "mlruns"),
    }


def test_gfn_data_dir_replaces_only_the_data_folder(tmp_path):
    default = _paths(None)
    assert _paths(tmp_path) == default | {
        "RAW_DIR": str(tmp_path / "raw"), "PROCESSED_DIR": str(tmp_path / "processed"),
    }


@pytest.mark.parametrize("case", INCOMPLETE_BUILDS)
def test_the_build_tests_do_not_skip_a_named_build(tmp_path, case):
    folder = tmp_path / "v3_tpyo"
    done = collect_with_build("tests/test_v3_build.py", folder, INCOMPLETE_BUILDS[case])
    assert done.returncode != 0
    assert f"GFN_DATA_DIR={folder}: no complete build" in done.stdout
    if case == "one table missing":  # with that table the same folder is accepted
        assert collect_with_build("tests/test_v3_build.py", folder, "").returncode == 0
