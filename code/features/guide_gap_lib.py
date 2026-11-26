"""Construct organization or detector folds and encode categorical features for cold-start evaluation."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

C = Path(__file__).resolve().parents[2]
CATS = ["org", "det", "title", "cat"]


def setup(mode, seed, fold):
    """Construct a seeded held-out fold and its chronological onboarding and evaluation indices."""
    inc = pd.read_parquet(f"{C}/data/incidents.parquet")
    inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
    unit = inc["OrgId"] if mode == "org" else inc["det"]
    size = unit.value_counts()
    elig = np.sort(size[size >= (50 if mode == "org" else 40)].index.values)
    rng = np.random.default_rng([seed, fold])
    perm = rng.permutation(elig)
    held = set(perm[fold::5])
    is_held = unit.isin(held).values
    order = inc.loc[is_held].sort_values("ts_first", kind="stable")
    rank = order.groupby(unit[is_held].loc[order.index]).cumcount()
    n_unit = unit[is_held].map(unit[is_held].value_counts())
    half = n_unit.loc[order.index] // 2
    H = order.index[rank.values < half.values]
    E = order.index[rank.values >= half.values]
    feats = [
        c
        for c in inc.columns
        if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat")
    ]
    return {
        "mode": mode,
        "inc": inc,
        "unit": unit,
        "held": held,
        "H": H,
        "E": E,
        "rank_H": rank.loc[H],
        "pool": inc.index[~is_held],
        "feats": feats,
    }


def encode(S, train_idx, test_idx, hide):
    """Encode infrequent and hidden identifiers consistently with the training split."""
    inc = S["inc"]
    X = inc[S["feats"]].copy()
    X["org"], X["det"], X["title"] = inc["OrgId"], inc["det"], inc["title"]
    X["cat"] = inc["cat"].astype("category").cat.codes
    for c in ["org", "det", "title"]:
        vc = X.loc[train_idx, c].value_counts()
        known = set(vc[vc >= 10].index)
        X[c] = X[c].where(X[c].isin(known), -1)
    if hide:
        col = "org" if S["mode"] == "org" else "det"
        X.loc[test_idx, col] = -1
        if S["mode"] == "det":
            X.loc[test_idx, "title"] = X.loc[test_idx, "title"].where(
                X.loc[test_idx, "title"].isin(set(X.loc[train_idx, "title"])), -1
            )
    for c in CATS:
        X[c] = X[c].astype("int64")
    return X


def fit(S, train_idx, seed, hide):
    """Train a LightGBM cold-start baseline on the selected incident rows."""
    inc = S["inc"]
    X = encode(S, train_idx, S["E"], hide)
    tr = np.array(train_idx)
    r = np.random.default_rng(seed).random(len(tr))
    va, tr = tr[r < 0.1], tr[r >= 0.1]
    params = dict(
        objective="multiclass",
        num_class=3,
        learning_rate=0.1,
        num_leaves=127,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        max_cat_threshold=64,
        cat_l2=10,
        cat_smooth=10,
        num_threads=16,
        seed=seed,
        verbose=-1,
    )
    dtr = lgb.Dataset(X.loc[tr], inc.loc[tr, "y"], categorical_feature=CATS, free_raw_data=False)
    dva = lgb.Dataset(X.loc[va], inc.loc[va, "y"], categorical_feature=CATS, reference=dtr)
    m = lgb.train(params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, X


def cold_probs(S, seed):
    """Predict held-out probabilities with unseen identifiers masked."""
    m, X = fit(S, S["pool"], seed, hide=True)
    P = m.predict(X.loc[S["E"]], num_iteration=m.best_iteration)
    prior = np.bincount(S["inc"].loc[S["pool"], "y"], minlength=3) / len(S["pool"])
    return P, prior
