"""Evaluate LightGBM refitting, prior corrections, tenant majority and CatBoost at each label budget."""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, f1_score

C = Path(__file__).resolve().parents[2]
(C / "work/results/first_test").mkdir(parents=True, exist_ok=True)
KS = [0, 5, 10, 20, 50]
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--catboost_device", default="GPU")
ap.add_argument("--newset", choices=["lock", "devA"], required=True)
args = ap.parse_args()
s = args.seed
t0 = time.time()
split = json.load(open(f"{C}/data/org_split.json"))
inc = pd.read_parquet(f"{C}/data/incidents.parquet")
if args.newset == "devA":
    inc = inc[~inc["OrgId"].isin(set(split["lock"]))].copy()
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
dev = np.array(sorted(split["dev"]))
if args.newset == "lock":
    new = set(split["lock"])
else:
    new = set(np.random.default_rng([s, 7]).permutation(dev)[s::5].tolist())
is_new = inc["OrgId"].isin(new).values
order = inc.loc[is_new].sort_values("ts_first", kind="stable")
rank = order.groupby("OrgId").cumcount()
half = order["OrgId"].map(order["OrgId"].value_counts()) // 2
H = order.index[rank.values < half.values]
E = order.index[rank.values >= half.values]
rank_H = rank.loc[H]
pool = inc.index[~is_new]
yE = inc.loc[E, "y"].values
oE = inc.loc[E, "OrgId"].values
prior = np.bincount(inc.loc[pool, "y"], minlength=3) / len(pool)
feats = [
    c
    for c in inc.columns
    if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat")
]
cats = ["org", "det", "title", "cat"]


def first_k(k):
    """Return the earliest available onboarding incidents up to the specified label budget."""
    return H[rank_H.values < k]


def score(p):
    """Summarize incident predictions on the current evaluation fold."""
    pr = p.argmax(1) if p.ndim == 2 else p
    acc_org = pd.Series(pr == yE).groupby(oE).mean().mean()
    return {
        "macro_f1": round(100 * f1_score(yE, pr, average="macro"), 3),
        "f1_BP_FP_TP": (100 * f1_score(yE, pr, average=None, labels=[0, 1, 2])).round(2).tolist(),
        "acc": round(100 * accuracy_score(yE, pr), 3),
        "acc_per_org_mean": round(100 * acc_org, 3),
    }


def encode(train_idx, hide):
    """Encode infrequent and hidden identifiers consistently with the training split."""
    X = inc[feats].copy()
    X["org"], X["det"], X["title"] = inc["OrgId"], inc["det"], inc["title"]
    X["cat"] = inc["cat"].astype("category").cat.codes
    for c in ["org", "det", "title"]:
        vc = X.loc[train_idx, c].value_counts()
        X[c] = X[c].where(X[c].isin(set(vc[vc >= 10].index)), -1)
    if hide:
        X.loc[E, "org"] = -1
    for c in cats:
        X[c] = X[c].astype("int64")
    return X


def split_val(train_idx):
    """Select training and early-stopping rows using the run seed."""
    tr = np.array(train_idx)
    r = np.random.default_rng(s).random(len(tr))
    return tr[r >= 0.1], tr[r < 0.1]


def lgb_probs(train_idx, hide):
    """Train the refit baseline and return evaluation probabilities and its stopping iteration."""
    X = encode(train_idx, hide)
    tr, va = split_val(train_idx)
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
        seed=s,
        verbose=-1,
    )
    dtr = lgb.Dataset(X.loc[tr], inc.loc[tr, "y"], categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X.loc[va], inc.loc[va, "y"], categorical_feature=cats, reference=dtr)
    m = lgb.train(params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m.predict(X.loc[E], num_iteration=m.best_iteration), int(m.best_iteration)


def cat_probs(train_idx):
    """Train the ordered categorical baseline and predict held-out incident probabilities."""
    X = inc[feats].copy()
    for c, src in [("org", "OrgId"), ("det", "det"), ("title", "title"), ("cat", "cat")]:
        X[c] = inc[src].astype(str)
    tr, va = split_val(train_idx)
    t1 = time.time()
    m = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=5000,
        depth=8,
        learning_rate=0.1,
        random_seed=s,
        task_type=args.catboost_device,
        early_stopping_rounds=50,
        verbose=False,
        thread_count=16,
    )
    m.fit(
        Pool(X.loc[tr], inc.loc[tr, "y"], cat_features=cats),
        eval_set=Pool(X.loc[va], inc.loc[va, "y"], cat_features=cats),
    )
    P = m.predict_proba(Pool(X.loc[E], cat_features=cats))
    return P, int(m.get_best_iteration()), round(time.time() - t1, 1)


def reweight(P, pri_by_org):
    """Adjust base probabilities by organization-specific class priors and renormalize each row."""
    Q = P.copy()
    for o in np.unique(oE):
        m = oE == o
        w = P[m] * (pri_by_org[o] / prior)
        Q[m] = w / w.sum(1, keepdims=True)
    return Q


def label_counts(k):
    """Count observed support labels by organization in the fixed BP, FP, TP class order."""
    if k == 0:
        return {o: np.zeros(3) for o in np.unique(oE)}
    hh = first_k(k)
    cnt = pd.crosstab(inc.loc[hh, "OrgId"], inc.loc[hh, "y"]).reindex(columns=[0, 1, 2], fill_value=0)
    return {o: (cnt.loc[o].values if o in cnt.index else np.zeros(3)) for o in np.unique(oE)}


res = {
    "newset": args.newset,
    "seed": s,
    "n_new_orgs": len(new),
    "n_H": int(len(H)),
    "n_E": int(len(E)),
    "train_prior": prior.round(4).tolist(),
}
P, it = lgb_probs(pool.append(H), hide=False)
res["hist"] = {**score(P), "iters": it}
PRED = {"hist": P.argmax(1)}
print("hist", res["hist"], f"{time.time() - t0:.0f}s", flush=True)
P0 = None
for name in ["C1", "C2", "C3", "C4", "C5"]:
    res[name] = {}

ent = [c for c in feats if c.startswith("ent_")]
prof = pd.concat(
    [pd.get_dummies(inc["cat"]).astype(float), inc[ent].div(inc[ent].sum(1).clip(lower=1), axis=0)], axis=1
)
prof["OrgId"] = inc["OrgId"].values
pool_orgs = inc.loc[pool, "OrgId"].value_counts()
pool_orgs = pool_orgs[pool_orgs >= 50].index
Ptr = prof.loc[pool].groupby("OrgId").mean().loc[pool_orgs]
lab_tr = (
    pd.crosstab(inc.loc[pool, "OrgId"], inc.loc[pool, "y"], normalize="index")
    .reindex(columns=[0, 1, 2], fill_value=0)
    .loc[pool_orgs]
)
Pnew = prof.loc[H].groupby("OrgId").mean()
A = Ptr.values / np.linalg.norm(Ptr.values, axis=1, keepdims=True)
B = Pnew.values / np.linalg.norm(Pnew.values, axis=1, keepdims=True)
top = np.argsort(-(B @ A.T), axis=1)[:, :20]
nbr = {o: lab_tr.values[top[i]].mean(0) for i, o in enumerate(Pnew.index)}
for k in KS:
    if k == 0:
        P0, it = lgb_probs(pool, hide=True)
        res["C1"][k] = {**score(P0), "iters": it}
    else:
        Pk, it = lgb_probs(pool.append(first_k(k)), hide=False)
        res["C1"][k] = {**score(Pk), "iters": it}
        if k == 10:
            PRED["C1"] = Pk.argmax(1)
    n = label_counts(k)
    res["C2"][k] = score(reweight(P0, {o: (n[o] + 5 * prior) / (n[o].sum() + 5) for o in n}))
    if k == 0:
        res["C3"][k] = score(P0)
    else:
        maj = {o: int(np.argmax(n[o])) if n[o].sum() else int(np.argmax(prior)) for o in n}
        res["C3"][k] = score(np.array([maj[o] for o in oE]))
    Pc, it, sec = cat_probs(pool.append(first_k(k)))
    res["C4"][k] = {**score(Pc), "iters": it, "gpu_sec": sec}
    res["C5"][k] = score(reweight(P0, {o: (n[o] + 5 * nbr[o]) / (n[o].sum() + 5) for o in n}))
    if k == 10:
        PRED["C2"] = reweight(P0, {o: (n[o] + 5 * prior) / (n[o].sum() + 5) for o in n}).argmax(1)
        PRED["C3"] = np.array([maj[o] for o in oE])
        PRED["C4"] = Pc.argmax(1)
        PRED["C5"] = reweight(P0, {o: (n[o] + 5 * nbr[o]) / (n[o].sum() + 5) for o in n}).argmax(1)
    print(
        k,
        {c: res[c][k]["macro_f1"] for c in ["C1", "C2", "C3", "C4", "C5"]},
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
np.savez(
    f"{C}/work/results/first_test/pilot_pred_controls_{args.newset}_s{s}.npz",
    E=np.array(E),
    y=yE,
    org=oE,
    **PRED,
)
with open(f"{C}/work/results/first_test/pilot_controls_{args.newset}_s{s}.json", "w") as f:
    json.dump(res, f, indent=1)
print("done", f"{time.time() - t0:.0f}s")
