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


def paired_difference(cases, ranking: dict, base: dict, draws: int = 5000) -> dict:
    """Difference in AC@1 on the same cases, resampling whole fault groups."""
    groups: dict[str, list[int]] = {}
    for c in cases:
        groups.setdefault(c.group, []).append(
            (ranking[c.case_id][0] == c.truth) - (base[c.case_id][0] == c.truth))
    names, rng = sorted(groups), random.Random(0)
    boot = sorted(statistics.fmean([d for g in rng.choices(names, k=len(names)) for d in groups[g]])
                  for _ in range(draws))
    return {"difference": round(statistics.fmean([d for g in names for d in groups[g]]), 3),
            "ci95": [round(boot[int(.025 * draws)], 3), round(boot[int(.975 * draws) - 1], 3)]}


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
    rankings = {"baro (published scaling)": {c.case_id: baro(c) for c in cases},
                "baro (std fallback)": {c.case_id: baro(c, std_fallback=True) for c in cases},
                "baro (near-constant filter, per window)": {c.case_id: baro(c, near_constant=True) for c in cases}}
    table = {"random": summarise(chance), **{n: score(cases, r) for n, r in rankings.items()}}

    if not args.baselines_only:
        features = {c.case_id: case_features(c) for c in cases}
        for model in MODELS:
            for split in SPLITS:
                name = f"{model} ({split})"
                rankings[name] = cross_validate(model, split, cases, features)
                table[name] = score(cases, rankings[name])

    # Control for a type prior: only five services are ever faulted, so rank only those.
    culprits = {c.truth for c in cases}
    only_culprits = {name: score(cases, {k: [s for s in v if s in culprits] for k, v in ranking.items()})
                     for name, ranking in rankings.items()}
    only_culprits["random"] = summarise([(c.group, [min(k, len(culprits)) / len(culprits) for k in KS])
                                         for c in cases])

    base = rankings["baro (std fallback)"]
    paired = {name: paired_difference(cases, ranking, base) for name, ranking in rankings.items()
              if name.startswith(tuple(MODELS))}

    report = {"cases": len(cases), "groups": len({c.group for c in cases}),
              "candidates": len(services(cases[0])),
              "features": None if args.baselines_only else feature_names(),
              "methods": table,
              "methods_ranking_only_culprits": only_culprits,
              "ac1_minus_baro_std_fallback": paired,
              "rankings": rankings}
    (OUT / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, m in table.items():
        print(f"{name:44s}" + "  ".join(f"{k} {m[k]['value']:.3f} [{m[k]['ci95'][0]:.2f}-{m[k]['ci95'][1]:.2f}]"
                                        for k in ("AC@1", "AC@3", "Avg@5")))
    print()
    print("AC@1 ranking only the five services that are ever faulted:")
    for name, m in only_culprits.items():
        print(f"{name:44s}{m['AC@1']['value']:.3f} {m['AC@1']['ci95']}")
    print()
    print("AC@1 minus baro (std fallback), 95% interval:")
    for name, m in paired.items():
        print(f"{name:44s}{m['difference']:+.3f} {m['ci95']}")


if __name__ == "__main__":
    main()
