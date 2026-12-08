# Evaluation protocol (committed before any model result)

**Data.** RCAEval RE2-SS: 90 fault-injection cases on Sock Shop (5 services x 6 fault types x 3 runs).

**Inputs, identical for every method.** Ten minutes of metrics either side of the fault start
time, and log-template counts for the same window. The start time is given, as in RCAEval.

**Candidates.** All 11 services in the telemetry, with each database folded into its service
(RCAEval's convention). Only 5 of them are ever faulted.

**Metrics.** AC@1, AC@3, Avg@5, with 95% intervals from resampling whole fault groups.

**Methods.**
- random ranking;
- BARO's RobustScorer, reimplemented from the published code;
- the same with a standard-deviation fallback when a metric's IQR is 0. **This variant was
  added after seeing the published form fail on these cases** (it ranked one mostly-zero disk
  metric first in 81 of 90). It is the bar the learned ranker has to beat;
- gradient boosting and logistic regression on per-service features, library default settings.
  No tuning.

**Hold-outs.**
- unseen-fault: leave one (service, fault type) group out;
- unseen-service: leave every case of one culprit service out;
- unseen-fault-type: leave one fault type out.

**Reporting rule.** All rows are published, including where the model loses.

## Amendment (added after the first model results, commit 58ffee8)

Two controls, neither of which changes a model or a feature:
- BARO with RCAEval's own `drop_near_constant` filter, to see whether the published tooling
  already avoids the mostly-zero metric;
- every method re-scored ranking only the five services that are ever faulted, to check for a
  learned prior on service type.

A paired group bootstrap of AC@1 against the standard-deviation variant is also reported.
No further model or feature changes are made on these 90 cases.
