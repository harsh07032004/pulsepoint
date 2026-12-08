"""Score the deterministic pipeline on real RE2-SS cases.

    python -m eval.run_re2 --cases all --name baseline
    python -m eval.run_re2 --cases dev --name no-counterfactual --ablation no-counterfactual

Writes eval/re2/<name>-<cases>.json. No LLM is used. Only the ranking is run: the twin,
fix rehearsal and report come after the sort in autopilot.run and cannot change it.
"""
import argparse
import json
import random
import statistics
import contextlib
import time
from pathlib import Path

from eval import labels
from backend.rank import autopilot
from eval.run_benchmark import ensure_case, no_topology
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


def rank_case(lab, name: str, ablation: str | None) -> dict:
    t0, ranked, error = time.monotonic(), [], None
    try:
        ensure_case(lab.case_id)
        with no_topology() if ablation == "no-topology" else contextlib.nullcontext():
            verdict = autopilot.run(lab.case_id, ledger_dir=Path("data/ledger_eval") / name,
                                    run_id=f"{name}-{lab.case_id}", twin_enabled=False,
                                    counterfactual_enabled=ablation != "no-counterfactual")
        ranked = [h.suspect_component for h in verdict.hypotheses]
    except Exception as exc:  # a case that fails counts as a miss and is reported
        error = f"{type(exc).__name__}: {exc}"
    return {"case_id": lab.case_id, "truth": lab.truth, "ranked": ranked, "error": error,
            "rank_of_truth": ranked.index(lab.truth) + 1 if lab.truth in ranked else None,
            "seconds": round(time.monotonic() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", choices=["all", "dev", "heldout"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ablation", choices=["no-counterfactual", "no-topology"], default=None)
    args = ap.parse_args()
    split = load_split()
    ids = split["dev"] + split["heldout"] if args.cases == "all" else split[args.cases]
    by_id = {x.case_id: x for x in labels.re2ss_cases()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.name}-{args.cases}.json"
    rows = []
    for i, case_id in enumerate(sorted(ids), 1):
        r = rank_case(by_id[case_id], args.name, args.ablation)
        rows.append(r)
        print(f"{i}/{len(ids)} {case_id} rank={r['rank_of_truth']} {r['seconds']}s {r['error'] or ''}",
              flush=True)
        path.write_text(json.dumps({"summary": summarise(rows), "runs": rows}, indent=1),
                        encoding="utf-8")
    print(json.dumps(summarise(rows), indent=1))


if __name__ == "__main__":
    main()
