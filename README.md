# PulsePoint: which microservice broke?

When one service in a distributed system fails, many others start to look unhealthy.
PulsePoint reads the metrics and logs around an incident and ranks the services most likely
to have caused it, showing the signals behind each suspect.

**[Live demo](https://harsh07032004.github.io/pulsepoint/)** (replays 90 recorded incidents)

## Result

On 90 injected faults in the Sock Shop microservice system, the true cause is ranked first in
**86%** of incidents and in the first three in **96%**, using a model that had never seen that
service as the culprit. Picking at random gives 9% and 27%.

| Method | AC@1 | AC@3 | Avg@5 |
|---|---|---|---|
| Random | 0.091 | 0.272 | 0.272 |
| BARO, published scaling | 0.067 | 0.956 | 0.764 |
| BARO, published scaling + RCAEval near-constant filter (per window) | 0.067 | 0.956 | 0.764 |
| **BARO, standard-deviation fallback** | 0.833 | 0.956 | 0.944 |
| Gradient boosting, unseen fault | 0.867 | 0.967 | 0.951 |
| Gradient boosting, unseen service | 0.856 | 0.956 | 0.938 |
| Gradient boosting, unseen fault type | 0.867 | 0.978 | 0.960 |
| Logistic regression, unseen fault | 0.900 | 0.978 | 0.962 |
| Logistic regression, unseen service | 0.856 | 0.956 | 0.936 |
| Logistic regression, unseen fault type | 0.900 | 0.978 | 0.969 |

AC@k: the true cause is among the first k suspects. Avg@5: mean of AC@1 to AC@5.
95% intervals are in [`results/results.json`](results/results.json).

### What these numbers do and do not show

- **The learned ranker does not clearly beat the corrected baseline.** It is 2 to 7 points
  higher on AC@1, but every 95% interval of the paired difference includes zero. Ninety
  incidents from 30 distinct faults cannot separate the two.
- **One scaling detail matters far more than the model.** BARO scales each metric by its
  pre-fault interquartile range, which is 0 for a mostly-zero metric, so raw disk bytes from a
  session database were ranked first in most incidents. Falling back to the standard deviation
  lifts AC@1 from 0.067 to 0.833. This is measured on our reimplementation of BARO's scorer,
  not on the original package. Ranking only the five services that are ever faulted, which
  leaves that database out, the published scaling scores 0.844.
- **Network delay is the weak spot** (AC@1 between 0.47 and 0.80): the callers of a slow
  service slow down too.
- **The fault start time is given**, as in the benchmark. This ranks causes; it does not
  detect incidents.
- **One system, injected faults.** Nothing here shows how it behaves on another architecture
  or on real production incidents.

The data, metrics and hold-outs were written down in [`results/PROTOCOL.md`](results/PROTOCOL.md)
and committed before the learned models were scored. The standard-deviation variant was added
after the published scaling failed, and two controls were added later; the protocol says so.

## How it works

1. **Deviation.** Every metric is measured against its own ten minutes before the fault.
2. **Features per service.** How far CPU, memory, disk, sockets, traffic, errors and latency
   moved, how soon, how that compares with the other services, what its callers and callees
   did, and whether its logs changed. No feature contains the service's name.
3. **Ranking.** A classifier scores each of the 11 services. Library-default settings: with 90
   incidents there is no honest way to tune.
4. **Evidence.** Each suspect comes with the metrics that moved most and when.

## Run it

```bash
pip install -r requirements.txt
python -m rca.fetch                          # 246 MB from Zenodo, checksum verified
python -m rca.cli data/re2_ss/orders_mem/1   # rank one incident
python -m rca.evaluate                       # every method, every incident
python -m rca.site                           # rebuild the demo data
python -m pytest                             # needs pytest
```

## Data

[RCAEval RE2](https://zenodo.org/records/14590730) Sock Shop telemetry, CC BY 4.0
(Pham et al., *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems*,
[arXiv:2412.17015](https://arxiv.org/abs/2412.17015)). BARO is by Pham et al., FSE 2024.

## Origin

PulsePoint began as our team's TechMCode 2026 project (National 2nd Runner-Up), built with
Mukunda K G, Nikshay Yadav, Sonika Jena and Mimansa Jain
([original repository](https://github.com/mukunda-17/pulsepoint)). This repository rebuilds
the root-cause ranking from scratch around one measurable question.
