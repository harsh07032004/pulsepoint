"""Load one RE2-SS case with the same preparation the RCAEval benchmark applies.

Every method here, the baselines included, gets exactly these inputs: ten minutes of
metrics either side of the fault start time, and the log-template counts for the same
window.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_ROWS = 600  # metrics are sampled once a second
LOG_ROWS = 40      # log templates are counted in 15 second bins


def to_service(name: str) -> str:
    """Service a column belongs to; a database is folded into its service."""
    return name.split("_")[0].replace("-db", "")


@dataclass
class Case:
    case_id: str   # e.g. carts_cpu-1
    truth: str     # service that was faulted (used for training labels and scoring only)
    fault: str     # fault type (used for splitting and reporting only)
    inject_time: int
    before: pd.DataFrame
    after: pd.DataFrame
    logs_before: pd.DataFrame
    logs_after: pd.DataFrame

    @property
    def group(self) -> str:
        """The three repeated runs of one fault share a group."""
        return self.case_id.rsplit("-", 1)[0]


def _window(frame: pd.DataFrame, t: int, rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame[frame.time < t].tail(rows), frame[frame.time >= t].head(rows)


def load_case(run_dir: Path) -> Case:
    run_dir = Path(run_dir)
    group, run = run_dir.parent.name, run_dir.name
    service, fault = group.rsplit("_", 1)
    inject_time = int((run_dir / "inject_time.txt").read_text().strip())

    metrics = pd.read_csv(run_dir / "simple_metrics.csv")
    metrics = metrics.loc[:, ~metrics.columns.str.endswith("_latency-50")]
    metrics = metrics.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    logs = pd.read_csv(run_dir / "logts.csv").fillna(0)

    before, after = _window(metrics, inject_time, METRIC_ROWS)
    logs_before, logs_after = _window(logs, inject_time, LOG_ROWS)
    return Case(f"{group}-{run}", service, fault, inject_time, before, after, logs_before, logs_after)


def load_all(root: Path = Path("data/re2_ss")) -> list[Case]:
    runs = sorted(p for p in Path(root).glob("*/*") if p.is_dir())
    return [load_case(p) for p in runs]
