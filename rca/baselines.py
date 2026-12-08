"""Reference methods the learned ranker has to beat."""
from rca.data import Case, to_service
from rca.deviation import robust_z


def services(case: Case) -> list[str]:
    """Candidate set shared by every method."""
    return sorted({to_service(c) for c in case.before.columns if c != "time"})


def baro(case: Case, std_fallback: bool = False, near_constant: bool = False) -> list[str]:
    """BARO's RobustScorer: rank metrics by their largest signed deviation.

    Reimplemented from RCAEval/e2e/baro.py; services follow the order of their first metric.
    std_fallback=True is our stronger variant (see rca.deviation).
    """
    scores = {column: float(z.max()) for column, z in robust_z(case, std_fallback, near_constant).items()}
    ranked: list[str] = []
    for column in sorted(scores, key=scores.get, reverse=True):
        if to_service(column) not in ranked:
            ranked.append(to_service(column))
    return ranked + [s for s in services(case) if s not in ranked]
