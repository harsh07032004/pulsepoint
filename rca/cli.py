"""Rank the likely root causes of one incident.

    python -m rca.cli data/re2_ss/carts_cpu/1

The model is trained on the other cases, never on the repeated runs of the same fault.
"""
import argparse
from pathlib import Path

from rca.data import load_all, load_case
from rca.features import case_features, evidence
from rca.model import fit, rank

MODEL = "logistic-regression"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path, help="folder with simple_metrics.csv, logts.csv, inject_time.txt")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    case = load_case(args.run_dir.resolve())
    training = [c for c in load_all() if c.group != case.group]
    model = fit(MODEL, training, {c.case_id: case_features(c) for c in training})

    for position, service in enumerate(rank(model, *case_features(case))[: args.top], 1):
        print(f"{position}. {service}")
        for item in evidence(case, service):
            when = item["seconds_after_start"]
            started = "stayed in range" if when is None else f"left its normal range {when}s after the fault"
            print(f"     {item['metric']:28s} {item['z']:>+12.1f}  {started}")


if __name__ == "__main__":
    main()
