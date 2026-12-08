"""Write site/data.json for the static demo from results/results.json and the raw cases.

    python -m rca.evaluate && python -m rca.site

Every ranking shown comes from a model that never saw the faulted service as a culprit
(the hardest of the three hold-outs).
"""
import json
from pathlib import Path

import numpy as np

from rca.data import Case, load_all
from rca.features import evidence

METHOD = "logistic-regression (unseen-service)"
BASELINE = "baro (std fallback)"
POINTS = 80


def series(case: Case, column: str) -> list[float]:
    """The metric across the whole window, averaged into POINTS buckets."""
    values = np.concatenate([case.before[column].to_numpy(float), case.after[column].to_numpy(float)])
    return [float(f"{bucket.mean():.4g}") for bucket in np.array_split(values, min(POINTS, len(values)))]


def case_entry(case: Case, ranked: list[str], baseline: list[str]) -> dict:
    suspects = []
    for service in ranked[:3]:
        metrics = evidence(case, service, top=2)
        for item in metrics:
            item["series"] = series(case, item["metric"])
        suspects.append({"service": service, "metrics": metrics})
    return {
        "id": case.case_id,
        "truth": case.truth,
        "fault": case.fault,
        "fault_at": len(case.before) / (len(case.before) + len(case.after)),
        "model_rank": ranked.index(case.truth) + 1,
        "baseline_rank": baseline.index(case.truth) + 1,
        "suspects": suspects,
    }


def main() -> None:
    report = json.loads(Path("results/results.json").read_text(encoding="utf-8"))
    rankings = report["rankings"]
    cases = [case_entry(c, rankings[METHOD][c.case_id], rankings[BASELINE][c.case_id]) for c in load_all()]
    table = {name: {k: m[k] for k in ("AC@1", "AC@3", "Avg@5")} for name, m in report["methods"].items()}
    out = Path("site/data.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"method": METHOD, "baseline": BASELINE, "methods": table, "cases": cases},
                              separators=(",", ":")), encoding="utf-8")
    print(f"{out}: {len(cases)} cases, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
