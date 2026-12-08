"""How far each metric moved after the fault, in robust units of its own normal range."""
import numpy as np

from rca.data import Case


def robust_z(case: Case, std_fallback: bool = True, near_constant: bool = False) -> dict[str, np.ndarray]:
    """Signed z-score of every post-fault point, scaled by the pre-fault median and IQR.

    Columns that are constant before or after the fault are dropped, and memory is read
    in megabytes, as in the published BARO code.

    A metric that is mostly zero has an IQR of 0. The published code then divides by 1,
    so one burst of raw bytes outranks everything; with std_fallback the standard
    deviation is used instead.

    near_constant applies RCAEval's drop_near_constant filter (at most 10% of values
    differ from the first), applied to each window separately.
    """
    out = {}
    for column in case.before.columns:
        if column == "time":
            continue
        a = case.before[column].to_numpy(dtype=float)
        b = case.after[column].to_numpy(dtype=float)
        if np.all(a == a[0]) or np.all(b == b[0]):
            continue
        if near_constant and (np.mean(a != a[0]) <= 0.1 or np.mean(b != b[0]) <= 0.1):
            continue
        if column.endswith("_mem"):
            a, b = a / 1e6, b / 1e6
        low, median, high = np.percentile(a, [25, 50, 75])
        scale = high - low
        if scale == 0:
            scale = a.std() if std_fallback else 1.0
        out[column] = (b - median) / scale
    return out
