"""Command-line flags of the pipeline entry points.

Only argument handling is tested: `run` is replaced, so nothing is generated.
The Spark pipeline has the same kind of `main`, but pyspark is not installed here.
"""

from pathlib import Path

import pytest

from src.data_generation import run_all
from src.dataset import pipeline as dataset_pipeline
from src.paths import PROCESSED_DIR, RAW_DIR, REPO_ROOT
from src.windows import DEFAULT_WINDOWS, Windows


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("SCALE", raising=False)
    monkeypatch.delenv("SEED", raising=False)


@pytest.fixture
def calls(monkeypatch):
    """Record the kwargs `main` passes to `run`, for both pipelines."""
    recorded = []
    for module in (run_all, dataset_pipeline):
        monkeypatch.setattr(module, "run", lambda **kwargs: recorded.append(kwargs))
    return recorded


def test_repo_root_is_the_project_folder():
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_generation_defaults(calls):
    run_all.main([])
    assert calls == [{"scale": "small", "seed": 42, "output_dir": RAW_DIR}]


def test_generation_env_vars_are_a_fallback(calls, monkeypatch):
    monkeypatch.setenv("SCALE", "full")
    monkeypatch.setenv("SEED", "7")
    run_all.main([])
    assert (calls[0]["scale"], calls[0]["seed"]) == ("full", 7)


def test_generation_flags_win_over_env_vars(calls, monkeypatch):
    monkeypatch.setenv("SCALE", "full")
    monkeypatch.setenv("SEED", "7")
    run_all.main(["--scale", "small", "--seed", "1", "--output-dir", "elsewhere"])
    assert calls == [{"scale": "small", "seed": 1, "output_dir": Path("elsewhere")}]


@pytest.mark.parametrize("name, value", [("SCALE", "huge"), ("SEED", "abc")])
def test_generation_rejects_bad_env_values(calls, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as exc:
        run_all.main([])
    assert exc.value.code == 2
    assert calls == []


def test_dataset_flags(calls):
    dataset_pipeline.main([])
    dataset_pipeline.main(
        ["--raw-dir", "r", "--processed-dir", "p", "--obs-start-week", "7", "--split-from", "s"]
    )
    assert calls == [
        {
            "raw_dir": RAW_DIR, "processed_dir": PROCESSED_DIR,
            "windows": DEFAULT_WINDOWS, "split_from": None,
        },
        {
            "raw_dir": Path("r"), "processed_dir": Path("p"),
            "windows": Windows(obs_start_week=7), "split_from": Path("s"),
        },
    ]
