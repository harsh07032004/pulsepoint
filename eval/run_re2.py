"""Score the deterministic pipeline on real RE2-SS cases.

    python -m eval.run_re2 --cases all --name baseline
    python -m eval.run_re2 --cases dev --name no-counterfactual --ablation no-counterfactual

Writes eval/re2/<name>-<cases>.json. No LLM is used.
"""
import argparse
import json
import random
import statistics
from dataclasses import asdict
from pathlib import Path

from eval import labels
from eval.run_benchmark import ABLATIONS, run_case
from eval.split import load_split

OUT = Path("eval/re2")


def summarise(rows: list[dict], seed: int = 42, draws: int = 2000) -> dict:
    """AC@1, AC@3 and Avg@5, with a 95% bootstrap interval that resamples whole
    fault groups (the three runs of one fault are not independent)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["case_id"].rsplit("-", 1)[0], []).append(r)

    def metrics(rs):
        hit = lambda r, k: r["rank_of_truth"] is not None and r["rank_of_truth"] <= k
        ac = {k: statistics.fmean(hit(r, k) for r in rs) for k in range(1, 6)}
        return {"AC@1": ac[1], "AC@3": ac[3], "Avg@5": statistics.fmean(ac.values())}

    rng, names = random.Random(seed), sorted(groups)
    boot = [metrics([r for g in rng.choices(names, k=len(names)) for r in groups[g]])
            for _ in range(draws)]
    out = {"n": len(rows), "groups": len(groups), "errors": sum(bool(r["error"]) for r in rows)}
    for key, value in metrics(rows).items():
        vals = sorted(b[key] for b in boot)
        out[key] = {"value": round(value, 3), "ci95": [round(vals[int(.025 * draws)], 3),
                                                      round(vals[int(.975 * draws) - 1], 3)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", choices=["all", "dev", "heldout"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ablation", choices=sorted(ABLATIONS), default=None)
    args = ap.parse_args()
    split = load_split()
    ids = split["dev"] + split["heldout"] if args.cases == "all" else split[args.cases]
    by_id = {x.case_id: x for x in labels.re2ss_cases()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.name}-{args.cases}.json"
    rows = []
    for i, case_id in enumerate(sorted(ids), 1):
        r = asdict(run_case(by_id[case_id], args.cases, args.name, fixed=True, ablation=args.ablation))
        rows.append(r)
        print(f"{i}/{len(ids)} {case_id} rank={r['rank_of_truth']} top1={r['top1']} "
              f"{r['wall_clock_s']}s {r['error'] or ''}", flush=True)
        path.write_text(json.dumps({"summary": summarise(rows), "runs": rows}, indent=1),
                        encoding="utf-8")
    print(json.dumps(summarise(rows), indent=1))


if __name__ == "__main__":
    main()
