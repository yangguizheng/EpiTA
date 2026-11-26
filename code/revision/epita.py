"""Train and evaluate the episodic adapter with organization-held-out early stopping."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

C = Path(__file__).resolve().parents[2]
KS = [0, 5, 10, 20, 50]
ap = argparse.ArgumentParser()
ap.add_argument("--newset", choices=["dev", "lock"], required=True)
ap.add_argument("--partition", choices=["A", "B"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument(
    "--variant", choices=["full", "no_levels", "no_nbr", "no_base", "k10_only", "counts_only"], default="full"
)
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()
assert (args.newset == "dev") == (args.partition is not None)
assert args.newset == "dev" or args.variant == "full", "ablations only on the development group"
EPI_KS = [10] if args.variant == "k10_only" else [5, 10, 20, 50]
s = args.seed
OUT = f"{C}/work/dry" if args.dry else f"{C}/work/results/revision"
os.makedirs(OUT, exist_ok=True)
tag = (f"dev{args.partition}" if args.newset == "dev" else "lock") + f"_{args.variant}_s{s}"
t0 = time.time()
T = {}
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
split = json.load(open(f"{C}/data/org_split.json"))
inc = pd.read_parquet(f"{C}/data/incidents.parquet")
if args.newset == "dev":
    inc = inc[~inc["OrgId"].isin(set(split["lock"]))].copy()
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
dev = np.array(sorted(split["dev"]))
if args.dry:
    keep = set(
        np.random.default_rng(99)
        .choice(inc["OrgId"].unique(), size=inc["OrgId"].nunique() // 20, replace=False)
        .tolist()
    ) | set(dev[::20].tolist())
    if args.newset == "lock":
        keep |= set(split["lock"][::20])
    inc = inc[inc["OrgId"].isin(keep)].copy()
    dev = np.array(sorted(set(dev) & keep))
inc = inc.reset_index(drop=True)
if args.newset == "lock":
    new = set(split["lock"]) & set(inc["OrgId"].unique())
else:
    new = set(np.random.default_rng([s, 7 if args.partition == "A" else 8]).permutation(dev)[s::5].tolist())
is_new = inc["OrgId"].isin(new).values
pool = inc.index[~is_new]
feats = [
    c
    for c in inc.columns
    if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat")
]
inc["cat_code"] = inc["cat"].astype("category").cat.codes.astype("int64")
prior = np.bincount(inc.loc[pool, "y"], minlength=3) / len(pool)


def halves(idx):
    """Split incidents within each organization at the chronological midpoint and retain support ranks."""
    o = inc.loc[idx].sort_values("ts_first", kind="stable")
    rank = o.groupby("OrgId").cumcount()
    half = o["OrgId"].map(o["OrgId"].value_counts()) // 2
    first = rank.values < half.values
    return o.index[first], o.index[~first], rank.loc[o.index[first]]


H, E, rank_H = halves(inc.index[is_new])
yE, oE = inc.loc[E, "y"].values, inc.loc[E, "OrgId"].values
lgb_params = dict(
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
    deterministic=True,
    force_row_wise=True,
)


def base_X(train_idx):
    """Encode categorical identifiers using frequencies in the training subset."""
    X = inc[feats].copy()
    X["det"], X["title"] = inc["det"], inc["title"]
    X["cat"] = inc["cat_code"]
    for c in ["det", "title"]:
        vc = inc.loc[train_idx, c].value_counts()
        X[c] = X[c].where(X[c].isin(set(vc[vc >= 10].index)), -1).astype("int64")
    return X


def fit_lgb(X, y, train_idx, cat_cols):
    """Fit the LightGBM base model with a seed-specific validation subset."""
    tr = np.array(train_idx)
    r = np.random.default_rng(s).random(len(tr))
    va, tr = tr[r < 0.1], tr[r >= 0.1]
    dtr = lgb.Dataset(X.loc[tr], y.loc[tr], categorical_feature=cat_cols, free_raw_data=False)
    dva = lgb.Dataset(X.loc[va], y.loc[va], categorical_feature=cat_cols, reference=dtr)
    return lgb.train(
        lgb_params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
    )


ts = time.time()
pool_orgs = inc.loc[pool, "OrgId"].unique()
ofold = dict(zip(pool_orgs, np.random.default_rng([s, 11]).integers(0, 4, len(pool_orgs))))
fold_of = inc.loc[pool, "OrgId"].map(ofold).values
# Cross-fitting prevents a training organization from supplying its own base predictions.
base = np.zeros((len(inc), 3))
for f in range(4):
    tr, te = pool[fold_of != f], pool[fold_of == f]
    X = base_X(tr)
    m = fit_lgb(X, inc["y"], tr, ["det", "title", "cat"])
    base[te] = m.predict(X.loc[te], num_iteration=m.best_iteration)
    log("base fold", f, len(tr), len(te))
T["train_base_crossfit_s"] = round(time.time() - ts, 2)
ts = time.time()
X = base_X(pool)
m = fit_lgb(X, inc["y"], pool, ["det", "title", "cat"])
T["train_base_full_s"] = round(time.time() - ts, 2)
ts = time.time()
base[E] = m.predict(X.loc[E], num_iteration=m.best_iteration)
T["infer_base_E_s"] = round(time.time() - ts, 3)
base[H] = m.predict(X.loc[H], num_iteration=m.best_iteration)
log("base full")


ts = time.time()
ent = [c for c in feats if c.startswith("ent_")]
prof = pd.concat(
    [pd.get_dummies(inc["cat"]).astype(float), inc[ent].div(inc[ent].sum(1).clip(lower=1), axis=0)], axis=1
)
prof["OrgId"] = inc["OrgId"].values
size = inc.loc[pool, "OrgId"].value_counts()
epi_orgs = size[size >= 50].index.values
S1, Q1, rank_S1 = halves(inc.index[inc["OrgId"].isin(set(epi_orgs)).values & ~is_new])
lab_mix = (
    pd.crosstab(inc.loc[pool, "OrgId"], inc.loc[pool, "y"], normalize="index")
    .reindex(columns=[0, 1, 2], fill_value=0)
    .loc[epi_orgs]
)
P_pool = prof.loc[S1].groupby("OrgId").mean().loc[epi_orgs]
A = P_pool.values / np.linalg.norm(P_pool.values, axis=1, keepdims=True)


def nbr_prior(profiles, exclude_self):
    """Average class frequencies across the nearest training organizations by profile cosine similarity."""
    B = profiles.values / np.linalg.norm(profiles.values, axis=1, keepdims=True)
    sim = B @ A.T
    if exclude_self:
        pos = {o: i for i, o in enumerate(epi_orgs)}
        for i, o in enumerate(profiles.index):
            sim[i, pos[o]] = -np.inf
    # Only training organizations contribute labels to the neighbor prior.
    top = np.argsort(-sim, axis=1)[:, :20]
    return {o: lab_mix.values[top[i]].mean(0) for i, o in enumerate(profiles.index)}


nbr_pool = nbr_prior(P_pool, exclude_self=True)
T["train_profiles_s"] = round(time.time() - ts, 2)
ts = time.time()
nbr_new = nbr_prior(prof.loc[H].groupby("OrgId").mean(), exclude_self=False)
T["onboard_profiles_and_neighbors_all_new_orgs_s"] = round(time.time() - ts, 3)
log("profiles")


def episode_features(sup, qry, nbr, k):
    """Build query features from support labels and label-free organization profiles."""
    out = pd.DataFrame(index=qry)
    out[["b0", "b1", "b2"]] = base[qry]
    out["k"] = k
    q = inc.loc[qry, ["OrgId", "cat", "det", "title"]]
    sp = inc.loc[sup, ["OrgId", "cat", "det", "title", "y"]]
    for key, name in [
        (["OrgId"], "org"),
        (["OrgId", "cat"], "cat"),
        (["OrgId", "det"], "det"),
        (["OrgId", "title"], "title"),
    ]:
        cols = [f"{name}_n{c}" for c in range(3)]
        if len(sp):
            cnt = pd.crosstab([sp[c] for c in key], sp["y"]).reindex(columns=[0, 1, 2], fill_value=0)
            cnt.columns = cols
            j = q[key].join(cnt, on=key)[cols].fillna(0).values
        else:
            j = np.zeros((len(q), 3))
        out[cols] = j
        tot = j.sum(1, keepdims=True)
        out[[f"{name}_p{c}" for c in range(3)]] = (j + prior) / (tot + 1)
        out[f"{name}_n"] = tot[:, 0]
    out[["nb0", "nb1", "nb2"]] = np.stack([nbr[o] for o in q["OrgId"].values])
    out["cat_code"] = inc.loc[qry, "cat_code"].values
    out["n_alerts"] = inc.loc[qry, "n_alerts"].values
    out["n_rows"] = inc.loc[qry, "n_rows"].values
    return out


def support_matching(F):
    """Back off from title to detector, category and organization until a labeled match is found."""
    pr = np.full(len(F), -1)
    for name in ["title", "det", "cat", "org"]:
        n = F[[f"{name}_n{c}" for c in range(3)]].values
        fill = (pr < 0) & (n.sum(1) > 0)
        pr[fill] = n[fill].argmax(1)
    return pr


def sm_counts_only(sup, qry):
    """Predict by hierarchical support counts without computing stacker features."""
    q = inc.loc[qry, ["OrgId", "cat", "det", "title"]]
    sp = inc.loc[sup, ["OrgId", "cat", "det", "title", "y"]]
    pr = np.full(len(q), -1)
    for key in (["OrgId", "title"], ["OrgId", "det"], ["OrgId", "cat"], ["OrgId"]):
        cnt = pd.crosstab([sp[c] for c in key], sp["y"]).reindex(columns=[0, 1, 2], fill_value=0)
        cnt.columns = ["n0", "n1", "n2"]
        j = q[key].join(cnt, on=key)[["n0", "n1", "n2"]].fillna(0).values
        fill = (pr < 0) & (j.sum(1) > 0)
        pr[fill] = j[fill].argmax(1)
    return pr


ts = time.time()
rows, ys = [], []
for k in EPI_KS:
    sup = S1[rank_S1.values < k]
    F = episode_features(sup, Q1, nbr_pool, k)
    rows.append(F)
    ys.append(inc.loc[Q1, "y"])
EP = pd.concat(rows, ignore_index=True)
EY = pd.concat(ys, ignore_index=True)
# Keep every budget of an organization on the same side of early stopping.
EO = np.concatenate([inc.loc[Q1, "OrgId"].values for _ in EPI_KS])
DROP = {
    "no_levels": [c for c in EP.columns if re.fullmatch(r"(cat|det|title)_(n|n\d|p\d)", c)],
    "no_nbr": ["nb0", "nb1", "nb2"],
    "no_base": ["b0", "b1", "b2"],
    "k10_only": [],
    "full": [],
    "counts_only": [c for c in EP.columns if not re.fullmatch(r"(org|cat|det|title)_(n|n\d|p\d)", c)],
}[args.variant]
EP = EP.drop(columns=DROP)
T["train_episodes_s"] = round(time.time() - ts, 2)
log("episodes", EP.shape, "dropped", DROP)
ts = time.time()
uo = np.unique(EO)
vo = np.random.default_rng(s).choice(uo, size=max(1, len(uo) // 10), replace=False)
vmask = np.isin(EO, vo)
CATF = ["cat_code"] if "cat_code" in EP.columns else []
dtr = lgb.Dataset(EP.loc[~vmask], EY.loc[~vmask], categorical_feature=CATF, free_raw_data=False)
dva = lgb.Dataset(EP.loc[vmask], EY.loc[vmask], categorical_feature=CATF, reference=dtr)
stacker = lgb.train(
    lgb_params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
)
T["train_stacker_s"] = round(time.time() - ts, 2)
log("org-grouped validation rows", int(vmask.sum()), "of", len(EP), "stacker", stacker.best_iteration)
if args.dry and args.newset == "lock":
    for k in KS:
        F = episode_features(H[rank_H.values < k], E, nbr_new, k)
        log("dry k", k, F.shape)
    log("dry lock: stopping before any prediction for the locked organizations")
    raise SystemExit(0)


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


res = {
    "newset": args.newset,
    "partition": args.partition,
    "variant": args.variant,
    "dropped": DROP,
    "stacker_features": list(EP.columns),
    "seed": s,
    "n_new_orgs": len(new),
    "n_E": int(len(E)),
    "n_episode_rows": int(len(EP)),
    "n_es_rows": int(vmask.sum()),
    "stacker_iters": int(stacker.best_iteration),
    "lgb_params": {k: v for k, v in lgb_params.items()},
    "P": {},
    "C6": {},
    "base": score(base[E]),
}
SAVE = {"E": np.array(E), "y": yE, "org": oE, "base_E": base[E].astype(np.float32)}
for k in KS:
    sup = H[rank_H.values < k]
    ts = time.time()
    F = episode_features(sup, E, nbr_new, k)
    t_feat = time.time() - ts
    ts = time.time()
    pk = stacker.predict(F.drop(columns=DROP), num_iteration=stacker.best_iteration)
    t_stack = time.time() - ts
    res["P"][k] = score(pk)
    SAVE[f"P_k{k}"] = pk.astype(np.float32)
    if k == 0:
        res["C6"][k] = score(base[E])
        SAVE[f"C6_k{k}"] = base[E].argmax(1)
    else:
        pr = support_matching(F)
        pr[pr < 0] = base[E][pr < 0].argmax(1)
        res["C6"][k] = score(pr)
        SAVE[f"C6_k{k}"] = pr
        if k == 10:
            T["infer_k10_episode_features_s"] = round(t_feat, 3)
            T["infer_k10_stacker_s"] = round(t_stack, 3)
            ts = time.time()
            pr2 = sm_counts_only(sup, E)
            T["infer_k10_support_matching_s"] = round(time.time() - ts, 3)
            assert (pr2 == pr).all()
    log("k", k, "done")
T["n_E"] = int(len(E))
T["n_new_orgs"] = len(new)
T["total_s"] = round(time.time() - t0, 1)
res["timing"] = T
np.savez_compressed(f"{OUT}/epita_{tag}.npz", **SAVE)
with open(f"{OUT}/epita_{tag}.json", "w") as f:
    json.dump(res, f, indent=1)
log("done", T)
