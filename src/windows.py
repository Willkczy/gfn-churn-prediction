"""Time windows of the churn task: baseline, observation, prediction.

The feature and the dataset pipeline take their window boundaries from here. Weeks are 1-indexed
calendar weeks (configs/temporal_conventions.md). The three windows always follow each other
without a gap:

    baseline | observation | prediction        default: weeks 1-4 | 5-8 | 9-10

`Windows()` is the project's standard window. `Windows(obs_start_week=7)` moves all three forward
by two weeks (3-6 | 7-10 | 11-12), which is what the retraining simulation uses.

Standard library only: the Spark environment imports this module too.
"""

import argparse
import datetime
from dataclasses import dataclass, fields

DATA_START = datetime.date(2024, 1, 1)  # calendar week 1 starts here
DATA_WEEKS = 12


def week_start(calendar_week: int) -> datetime.date:
    return DATA_START + datetime.timedelta(weeks=calendar_week - 1)


@dataclass(frozen=True)
class Windows:
    obs_start_week: int = 5
    obs_weeks: int = 4
    baseline_weeks: int = 4
    pred_weeks: int = 2

    def __post_init__(self) -> None:
        if self.obs_weeks < 2:
            raise ValueError("obs_weeks must be at least 2: the features include a trend over weeks")
        if self.baseline_weeks < 1 or self.pred_weeks < 1:
            raise ValueError("baseline_weeks and pred_weeks must be at least 1")
        if self.obs_start_week - self.baseline_weeks < 1:
            raise ValueError(f"the baseline would start before week 1: {self}")
        if self.obs_start_week + self.obs_weeks - 1 > DATA_WEEKS:
            raise ValueError(f"the observation window ends after week {DATA_WEEKS}: {self}")

    # Every end is exclusive.
    @property
    def baseline_start(self) -> datetime.date:
        return week_start(self.obs_start_week - self.baseline_weeks)

    @property
    def obs_start(self) -> datetime.date:
        """Also the end of the baseline."""
        return week_start(self.obs_start_week)

    @property
    def obs_end(self) -> datetime.date:
        """The prediction cutoff. Also the start of the prediction window."""
        return week_start(self.obs_start_week + self.obs_weeks)

    @property
    def pred_end(self) -> datetime.date:
        return week_start(self.obs_start_week + self.obs_weeks + self.pred_weeks)

    @property
    def has_labels(self) -> bool:
        """False if the prediction window runs past the data, so nobody's churn is known yet."""
        return self.pred_end <= week_start(DATA_WEEKS + 1)

    def __str__(self) -> str:
        first = self.obs_start_week
        last = first + self.obs_weeks - 1
        return (
            f"baseline weeks {first - self.baseline_weeks}-{first - 1}, observation "
            f"{first}-{last}, prediction {last + 1}-{last + self.pred_weeks}"
        )


DEFAULT_WINDOWS = Windows()


def add_window_arguments(parser: argparse.ArgumentParser) -> None:
    """Add one option per field, e.g. `--obs-start-week 7`."""
    for field in fields(Windows):
        parser.add_argument(
            f"--{field.name.replace('_', '-')}", type=int, default=field.default,
            help="calendar week, 1-indexed (default: %(default)s)"
            if field.name.endswith("_week") else "default: %(default)s",
        )


def windows_from(args: argparse.Namespace) -> Windows:
    return Windows(**{f.name: getattr(args, f.name) for f in fields(Windows)})
