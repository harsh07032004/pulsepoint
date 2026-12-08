"""Learned ranker: a classifier scores every candidate service of an unseen case."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rca.data import Case

# Library defaults on purpose: with 90 cases there is no honest way to tune them.
MODELS = {
    "gradient-boosting": lambda: GradientBoostingClassifier(random_state=0),
    "logistic-regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
}

# How cases are held out. The model never sees any case sharing the key with the test case.
SPLITS = {
    "unseen-fault": lambda case: case.group,    # this service + fault type never seen
    "unseen-service": lambda case: case.truth,  # this service never seen as the culprit
    "unseen-fault-type": lambda case: case.fault,
}


def rank(model, names: list[str], rows: np.ndarray) -> list[str]:
    scores = model.predict_proba(rows)[:, 1]
    return [names[i] for i in np.argsort(-scores, kind="stable")]


def fit(model_name: str, cases: list[Case], features: dict):
    x = np.vstack([features[c.case_id][1] for c in cases])
    y = np.concatenate([[s == c.truth for s in features[c.case_id][0]] for c in cases])
    return MODELS[model_name]().fit(x, y)


def cross_validate(model_name: str, split: str, cases: list[Case], features: dict) -> dict[str, list[str]]:
    """Ranking for every case from a model trained without its held-out key."""
    key = SPLITS[split]
    rankings = {}
    for value in sorted({key(c) for c in cases}):
        model = fit(model_name, [c for c in cases if key(c) != value], features)
        for case in (c for c in cases if key(c) == value):
            rankings[case.case_id] = rank(model, *features[case.case_id])
    return rankings
