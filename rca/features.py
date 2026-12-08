"""One feature row per (case, candidate service).

No feature names the service. Each describes how its telemetry moved, relative to its
own normal range and to the other services in the same case.
"""
import numpy as np

from rca.baselines import baro, services
from rca.data import Case, to_service
from rca.deviation import robust_z

SIGNALS = ["cpu", "mem", "diskio", "socket", "workload", "error", "latency-90"]
ONSET_Z = 3.0

# Sock Shop's published call graph: caller -> callees.
CALLS = {
    "front-end": ["catalogue", "carts", "orders", "user", "payment", "shipping", "session"],
    "orders": ["carts", "payment", "shipping", "user"],
    "shipping": ["rabbitmq"],
    "queue-master": ["rabbitmq"],
    "rabbitmq-exporter": ["rabbitmq"],
}


def _log(x: float) -> float:
    return float(np.log1p(max(x, 0.0)))


def _onset(z: np.ndarray) -> int:
    hits = np.flatnonzero(np.abs(z) > ONSET_Z)
    return int(hits[0]) if hits.size else len(z)


def _log_features(case: Case, service: str) -> list[float]:
    columns = [c for c in case.logs_before.columns if c != "time" and to_service(c) == service]
    if not columns:
        return [0.0, 0.0, 0.0]
    before = case.logs_before[columns].mean()
    after = case.logs_after[columns].mean()
    volume = float(np.log((after.sum() + 1) / (before.sum() + 1)))
    new_templates = float(((before == 0) & (after > 0)).sum())
    jump = (np.abs(after - before) / (case.logs_before[columns].std().fillna(0) + 1)).max()
    return [volume, new_templates, _log(float(jump))]


def feature_names() -> list[str]:
    names = []
    for signal in SIGNALS:
        names += [f"{signal}_up", f"{signal}_down", f"{signal}_share"]
    return names + ["peak", "peak_share", "baro_rank", "onset_delay", "callers_peak",
                    "callees_peak", "log_volume", "log_new_templates", "log_jump"]


def case_features(case: Case) -> tuple[list[str], np.ndarray]:
    z = robust_z(case)
    names = services(case)
    up = {s: dict.fromkeys(SIGNALS, 0.0) for s in names}
    down = {s: dict.fromkeys(SIGNALS, 0.0) for s in names}
    onset = dict.fromkeys(names, len(case.after))
    for column, values in z.items():
        service, signal = to_service(column), column.split("_", 1)[1]
        up[service][signal] = max(up[service][signal], _log(values.max()))
        down[service][signal] = max(down[service][signal], _log(-values.min()))
        onset[service] = min(onset[service], _onset(values))

    peak = {s: max(max(up[s].values()), max(down[s].values())) for s in names}
    top = {sig: max(max(up[s][sig], down[s][sig]) for s in names) for sig in SIGNALS}
    first = min(onset.values())
    order = baro(case, std_fallback=True)

    rows = []
    for s in names:
        row = []
        for sig in SIGNALS:
            share = max(up[s][sig], down[s][sig]) / top[sig] if top[sig] else 0.0
            row += [up[s][sig], down[s][sig], share]
        callers = [peak[c] for c, callees in CALLS.items() if s in callees and c in peak]
        callees = [peak[c] for c in CALLS.get(s, []) if c in peak]
        row += [
            peak[s],
            peak[s] / max(peak.values()) if max(peak.values()) else 0.0,
            order.index(s) / len(order),
            (onset[s] - first) / len(case.after),
            max(callers, default=0.0),
            max(callees, default=0.0),
            *_log_features(case, s),
        ]
        rows.append(row)
    return names, np.array(rows)


def evidence(case: Case, service: str, top: int = 3) -> list[dict]:
    """The metrics that moved most for one suspect: what an engineer should look at."""
    z = {c: v for c, v in robust_z(case).items() if to_service(c) == service}
    ranked = sorted(z, key=lambda c: np.abs(z[c]).max(), reverse=True)[:top]
    out = []
    for column in ranked:
        values = z[column]
        peak = float(values[np.abs(values).argmax()])
        onset = _onset(values)
        out.append({"metric": column, "z": round(peak, 1),
                    "seconds_after_start": onset if onset < len(values) else None})
    return out
