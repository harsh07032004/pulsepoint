"""Score every method on every case and write results/results.json.

    python -m rca.evaluate --baselines-only
    python -m rca.evaluate
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np

from rca.baselines import baro, services
from rca.data import load_all
from rca.features import case_features, feature_names
from rca.model import MODELS, SPLITS, cross_validate

OUT = Path("results")
KS = range(1, 6)


def hits(ranked: list[str], truth: str) -> list[float]:
    return [float(truth in ranked[:k]) for k in KS]


def summarise(per_case: list[tuple[str, list[float]]], draws: int = 2000) -> dict:
    """AC@1, AC@3 and Avg@5 with 95% intervals from resampling whole fault groups."""
    groups: dict[str, list[list[float]]] = {}
    for group, h in per_case:
        groups.setdefault(group, []).append(h)
    names = sorted(groups)

    def metrics(rows):
        mean = np.mean(rows, axis=0)
        return {"AC@1": mean[0], "AC@3": mean[2], "Avg@5": mean.mean()}

    rng = random.Random(0)
    boot = [metrics([h for g in rng.choices(names, k=len(names)) for h in groups[g]]) for _ in range(draws)]
    out = {}
    for key, value in metrics([h for _, h in per_case]).items():
        sample = sorted(b[key] for b in boot)
        out[key] = {"value": round(float(value), 3),
                    "ci95": [round(float(sample[int(.025 * draws)]), 3), round(float(sample[int(.975 * draws) - 1]), 3)]}
    return out


def score(cases, rankings: dict[str, list[str]]) -> dict:
    per_case = [(c.group, hits(rankings[c.case_id], c.truth)) for c in cases]
    out = summarise(per_case)
    out["AC@1_by_fault"] = {
        fault: round(statistics.fmean(h[0] for c, (_, h) in zip(cases, per_case) if c.fault == fault), 3)
        for fault in sorted({c.fault for c in cases})
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()
    cases = load_all()
    OUT.mkdir(exist_ok=True)

    chance = [(c.group, [min(k, len(services(c))) / len(services(c)) for k in KS]) for c in cases]
    rankings = {"baro (as published)": {c.case_id: baro(c) for c in cases},
                "baro (std fallback)": {c.case_id: baro(c, std_fallback=True) for c in cases}}
    table = {"random": summarise(chance), **{n: score(cases, r) for n, r in rankings.items()}}

    if not args.baselines_only:
        features = {c.case_id: case_features(c) for c in cases}
        for model in MODELS:
            for split in SPLITS:
                name = f"{model} ({split})"
                rankings[name] = cross_validate(model, split, cases, features)
                table[name] = score(cases, rankings[name])

    report = {"cases": len(cases), "groups": len({c.group for c in cases}),
              "candidates": len(services(cases[0])),
              "features": None if args.baselines_only else feature_names(),
              "methods": table,
              "rankings": rankings}
    (OUT / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, m in table.items():
        print(f"{name:44s}" + "  ".join(f"{k} {m[k]['value']:.3f} [{m[k]['ci95'][0]:.2f}-{m[k]['ci95'][1]:.2f}]"
                                        for k in ("AC@1", "AC@3", "Avg@5")))
        if "AC@1_by_fault" in m:
            print(" " * 6 + "AC@1 by fault:", m["AC@1_by_fault"])


if __name__ == "__main__":
    main()
