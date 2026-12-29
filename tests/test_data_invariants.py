"""Invariant checks against the real generated dataset under data/processed/, or under the folder in
the environment variable GFN_DATA_DIR (src/paths.py).

Without that variable they are skipped when data/processed/ (or its expected files) is absent, e.g. in
CI where data is never generated. With it, missing files are an error: whoever names a build wants
it checked, and a mistyped folder must not look like a passed run.
"""

import os

import pandas as pd
import pytest

from src.dataset.validate import CHECKS, load_datasets
from src.paths import PROCESSED_DIR

_SPLITS = ("train", "val", "test")
_XGB_FILES = {s: PROCESSED_DIR / f"xgboost_{s}.parquet" for s in _SPLITS}

_DATA_PRESENT = all(p.exists() for p in _XGB_FILES.values())
if os.environ.get("GFN_DATA_DIR") and not _DATA_PRESENT:
    raise FileNotFoundError(f"GFN_DATA_DIR={os.environ['GFN_DATA_DIR']}: no dataset in {PROCESSED_DIR}")

pytestmark = pytest.mark.data

skip_if_no_data = pytest.mark.skipif(
    not _DATA_PRESENT, reason="data/processed/*.parquet not present"
)


@skip_if_no_data
def test_churn_rate_within_expected_band():
    rates = []
    for path in _XGB_FILES.values():
        df = pd.read_parquet(path, columns=["churn"])
        rates.append(df["churn"].mean())

    for rate in rates:
        assert 0.12 <= rate <= 0.18, f"churn rate {rate:.1%} outside the 12-18% v3 band (R1b)"


@skip_if_no_data
def test_train_val_test_user_ids_disjoint():
    id_sets = {}
    for split, path in _XGB_FILES.items():
        df = pd.read_parquet(path, columns=[])
        id_sets[split] = set(df.index)

    assert id_sets["train"].isdisjoint(id_sets["val"])
    assert id_sets["train"].isdisjoint(id_sets["test"])
    assert id_sets["val"].isdisjoint(id_sets["test"])


@skip_if_no_data
def test_no_persona_column_in_xgboost_files():
    for path in _XGB_FILES.values():
        df = pd.read_parquet(path)
        assert "persona" not in df.columns, f"{path.name} leaks the persona column"


@pytest.fixture(scope="module")
def datasets():
    return load_datasets()


@skip_if_no_data
@pytest.mark.parametrize("name", CHECKS)
def test_validation_check(datasets, name):
    """Same checks as `python -m src.dataset.validate`, one test each."""
    CHECKS[name](datasets)
