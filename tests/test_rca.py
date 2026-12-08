import dataclasses
import zipfile

import numpy as np
import pandas as pd

from rca.baselines import baro, services
from rca.data import Case, load_case, to_service
from rca.deviation import robust_z
from rca.features import case_features, evidence, feature_names
from rca.fetch import extract


def make_case() -> Case:
    rng = np.random.default_rng(0)

    def frame(n, start, spike):
        return pd.DataFrame({
            "time": np.arange(start, start + n),
            "carts_cpu": rng.normal(10, 1, n) + (50 if spike else 0),
            "orders_cpu": rng.normal(10, 1, n),
            "user_cpu": rng.normal(10, 1, n),
        })

    logs = pd.DataFrame({"time": np.arange(40), "carts_1": np.zeros(40)})
    return Case("carts_cpu-1", "carts", "cpu", 600, frame(600, 0, False), frame(600, 600, True), logs, logs)


def test_database_is_folded_into_its_service():
    assert to_service("carts-db_cpu") == "carts"
    assert to_service("front-end_latency-90") == "front-end"


def test_faulted_service_ranks_first():
    case = make_case()
    assert baro(case)[0] == "carts"
    assert evidence(case, "carts")[0]["metric"] == "carts_cpu"


def test_mostly_zero_metric_cannot_win_on_raw_units():
    case = make_case()
    case.before["user_diskio"] = [0.0] * 590 + [4096.0] * 10
    case.after["user_diskio"] = [0.0] * 590 + [8192.0] * 10
    assert robust_z(case, std_fallback=False)["user_diskio"].max() == 8192
    assert robust_z(case)["user_diskio"].max() < 100


def test_features_ignore_the_answer():
    case = make_case()
    hidden = dataclasses.replace(case, truth="user", fault="disk", case_id="x_y-9")
    names, rows = case_features(case)
    assert names == services(case)
    assert rows.shape == (len(names), len(feature_names()))
    assert np.array_equal(rows, case_features(hidden)[1])


def test_loader_splits_at_the_fault(tmp_path):
    run = tmp_path / "carts_cpu" / "2"
    run.mkdir(parents=True)
    (run / "inject_time.txt").write_text("1000")
    pd.DataFrame({"time": range(0, 2000), "carts_cpu": 1.0, "carts_latency-50": 1.0}).to_csv(
        run / "simple_metrics.csv", index=False)
    pd.DataFrame({"time": range(0, 2000, 15), "carts_1": 1}).to_csv(run / "logts.csv", index=False)
    case = load_case(run)
    assert (case.truth, case.fault, case.group) == ("carts", "cpu", "carts_cpu")
    assert len(case.before) == len(case.after) == 600
    assert case.before.time.max() < 1000 <= case.after.time.min()
    assert "carts_latency-50" not in case.before


def test_extract_writes_only_expected_paths(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("RE2-SS/carts_cpu/1/inject_time.txt", "1")
        z.writestr("RE2-SS/../../evil.txt", "x")
    assert extract(archive, tmp_path / "out") == 1
    assert not (tmp_path / "evil.txt").exists()
