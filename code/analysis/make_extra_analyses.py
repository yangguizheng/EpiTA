"""Analyze support growth, category coverage and organization-level differences from saved predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

(Path(__file__).resolve().parents[2] / "work" / "analysis").mkdir(parents=True, exist_ok=True)
N = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[2] / "work" / "analysis" / "extra_numbers.json"
K = 10
GR = ["BP", "FP", "TP"]

inc = pd.read_parquet(N / "data/incidents.parquet").reset_index(drop=True)
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
lock = set(json.load(open(N / "data/org_split.json"))["lock"])
is_new = inc["OrgId"].isin(lock).values
pool = inc.index[~is_new]
feats = [
    c
    for c in inc.columns
    if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat")
]
prior = np.bincount(inc.loc[pool, "y"], minlength=3) / len(pool)


def halves(idx):
    """Split incidents within each organization at the chronological midpoint and retain support ranks."""
    o = inc.loc[idx].sort_values("ts_first", kind="stable")
    rank = o.groupby("OrgId").cumcount()
    half = o["OrgId"].map(o["OrgId"].value_counts()) // 2
    first = rank.values < half.values
    return o.index[first], o.index[~first], rank.loc[o.index[first]]


H, E_split, rank_H = halves(inc.index[is_new])
S = H[rank_H.values < K]

pp = [np.load(N / f"results/first_test/pilot_pred_proto_lock_s{s}.npz") for s in range(5)]
pc = [np.load(N / f"results/first_test/pilot_pred_controls_lock_s{s}.npz") for s in range(5)]
E, y, org = pp[0]["E"], pp[0]["y"], pp[0]["org"]
for z in pp + pc:
    assert np.array_equal(z["E"], E) and np.array_equal(z["y"], y) and np.array_equal(z["org"], org)
assert set(E.tolist()) == set(E_split.tolist())
assert np.array_equal(inc.loc[E, "y"].values, y) and np.array_equal(inc.loc[E, "OrgId"].values, org)
arms = {"P": [z["P"] for z in pp], "C6": [z["C6"] for z in pp]}
for a in ["C1", "C2", "C3", "C4", "C5", "hist"]:
    arms[a] = [z[a] for z in pc]
ok = {a: np.array([p == y for p in v]) for a, v in arms.items()}
out = {
    "k": K,
    "n_eval": int(len(E)),
    "n_orgs": int(len(np.unique(org))),
    "prior_BP_FP_TP": prior.round(4).tolist(),
}


cat = inc.loc[E, "cat"].values
out["by_category"] = {}
for c, n in pd.Series(cat).value_counts().items():
    m = cat == c
    out["by_category"][c] = {
        "n": int(n),
        "share": float(n / len(E)),
        "n_orgs": int(len(np.unique(org[m]))),
        "grade_mix": (np.bincount(y[m], minlength=3) / n).round(4).tolist(),
        **{f"acc_{a}": (100 * ok[a][:, m].mean(1)).round(3).tolist() for a in ok},
    }


orgs, inv = np.unique(org, return_inverse=True)
nE = np.bincount(inv)
L = inc[is_new]
mix = (
    pd.crosstab(L["OrgId"], L["y"], normalize="index")
    .reindex(columns=[0, 1, 2], fill_value=0)
    .loc[orgs]
    .values
)
tv = 0.5 * np.abs(mix - prior).sum(1)
acc_org = {
    a: np.mean([np.bincount(inv, weights=ok[a][s].astype(float)) / nE for s in range(5)], 0) for a in ok
}
edges = np.quantile(tv, [0, 0.2, 0.4, 0.6, 0.8, 1])
quint = np.clip(np.searchsorted(edges, tv, side="right") - 1, 0, 4)
out["by_deviation"] = {
    "quintile_edges": edges.round(4).tolist(),
    "n_per_quintile": np.bincount(quint).tolist(),
    "median_tv": float(np.median(tv)),
    "mean_acc_by_quintile": {
        a: [round(float(100 * acc_org[a][quint == q].mean()), 3) for q in range(5)] for a in ok
    },
    "spearman_tv_acc": {
        a: round(float(pd.Series(tv).corr(pd.Series(acc_org[a]), method="spearman")), 3) for a in ok
    },
    "per_org": {
        "org": orgs.tolist(),
        "tv": tv.round(5).tolist(),
        "n_eval": nE.tolist(),
        **{f"acc_{a}": acc_org[a].round(5).tolist() for a in ok},
    },
}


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
PH = prof.loc[H].groupby("OrgId").mean()
B = PH.values / np.linalg.norm(PH.values, axis=1, keepdims=True)
top = np.argsort(-(B @ A.T), axis=1)[:, :20]
nbr = {o: lab_mix.values[top[i]].mean(0) for i, o in enumerate(PH.index)}

q = inc.loc[E, ["OrgId", "cat", "det", "title"]]
sp = inc.loc[S, ["OrgId", "cat", "det", "title", "y"]]
F = {}
for key, name in [
    (["OrgId"], "org"),
    (["OrgId", "cat"], "cat"),
    (["OrgId", "det"], "det"),
    (["OrgId", "title"], "title"),
]:
    cnt = pd.crosstab([sp[c] for c in key], sp["y"]).reindex(columns=[0, 1, 2], fill_value=0)
    cnt.columns = [0, 1, 2]
    F[name] = q[key].join(cnt, on=key)[[0, 1, 2]].fillna(0).values.astype(int)
catonly = (F["title"].sum(1) == 0) & (F["det"].sum(1) == 0) & (F["cat"].sum(1) > 0)
assert (F["org"].sum(1) == K).all()
c6_cat = F["cat"].argmax(1)
assert np.array_equal(arms["C6"][0][catonly], c6_cat[catonly])
P_all = ok["P"].all(0)
P_none = (~ok["P"]).all(0)
fix = catonly & P_all & ~ok["C6"][0]
brk = catonly & P_none & ok["C6"][0]
out["category_only"] = {
    "n": int(catonly.sum()),
    "share": float(catonly.mean()),
    "P_right_C6_wrong_per_seed": [int((catonly & ok["P"][s] & ~ok["C6"][0]).sum()) for s in range(5)],
    "P_wrong_C6_right_per_seed": [int((catonly & ~ok["P"][s] & ok["C6"][0]).sum()) for s in range(5)],
    "P_right_all_seeds_C6_wrong": int(fix.sum()),
    "P_wrong_all_seeds_C6_right": int(brk.sum()),
}


nE_org = pd.Series(org).value_counts()
oc = pd.Series(org[fix]).value_counts()
by_size = sorted(oc.index, key=lambda o: (nE_org[o], o))
o_ex = int(by_size[len(by_size) // 2])
cand = np.where(fix & (org == o_ex))[0]
i = int(cand[0])
ex = {
    "rule": "median-size organization among those with category-only incidents fixed by EpiTA in all seeds",
    "n_orgs_with_fix": int(len(oc)),
    "org": o_ex,
    "eval_index": i,
    "incident_row": int(E[i]),
    "category": str(cat[i]),
    "grade": GR[y[i]],
    "org_n_incidents": int((inc["OrgId"] == o_ex).sum()),
    "org_n_eval": int(nE_org[o_ex]),
    "org_n_catonly": int((catonly & (org == o_ex)).sum()),
    "org_n_catonly_fix": int(len(cand)),
    "counts": {n: F[n][i].tolist() for n in F},
    "smoothed": {n: ((F[n][i] + prior) / (F[n][i].sum() + 1)).round(3).tolist() for n in F},
    "neighbor_prior": nbr[o_ex].round(3).tolist(),
    "support_categories": sp[sp["OrgId"] == o_ex]
    .groupby("cat")["y"]
    .apply(lambda v: np.bincount(v, minlength=3).tolist())
    .to_dict(),
    "pred": {a: [GR[p[i]] for p in arms[a]] for a in arms},
    "n_alerts": int(inc.loc[E[i], "n_alerts"]),
    "n_rows": int(inc.loc[E[i], "n_rows"]),
}
out["example"] = ex


out["support_growth"] = {}
for k in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]:
    spk = inc.loc[H[rank_H.values < k], ["OrgId", "cat", "det", "title", "y"]]
    G = {}
    for key, name in [
        (["OrgId"], "org"),
        (["OrgId", "cat"], "cat"),
        (["OrgId", "det"], "det"),
        (["OrgId", "title"], "title"),
    ]:
        cnt = pd.crosstab([spk[c] for c in key], spk["y"]).reindex(columns=[0, 1, 2], fill_value=0)
        cnt.columns = [0, 1, 2]
        G[name] = q[key].join(cnt, on=key)[[0, 1, 2]].fillna(0).values
    lvl = np.where(
        G["title"].sum(1) > 0, 0, np.where(G["det"].sum(1) > 0, 1, np.where(G["cat"].sum(1) > 0, 2, 3))
    )
    maj = np.choose(lvl, [G["title"].argmax(1), G["det"].argmax(1), G["cat"].argmax(1), G["org"].argmax(1)])
    out["support_growth"][k] = {
        nm: {"share": float((lvl == j).mean()), "agree": float((maj == y)[lvl == j].mean())}
        for j, nm in enumerate(["title", "detector", "category", "none"])
    }
    out["support_growth"][k]["overall_agree"] = float((maj == y).mean())
g10 = out["support_growth"][10]
assert abs(g10["category"]["share"] - catonly.mean()) < 1e-12
assert abs(g10["overall_agree"] - ok["C6"][0].mean()) < 1e-12


from sklearn.metrics import f1_score

mf = lambda m, p: 100 * f1_score(y[m], p[m], average="macro")
allm = np.ones(len(y), bool)
gain_inc = ok["P"].mean(0) - ok["C6"][0]
contrib = pd.Series(gain_inc).groupby(org).sum().sort_values(ascending=False)
top = int(contrib.index[0])
out["concentration"] = {
    "macro_f1_diff_all": round(float(np.mean([mf(allm, p) for p in arms["P"]]) - mf(allm, arms["C6"][0])), 3),
    "top_org": top,
    "top_org_n_eval": int(nE_org[top]),
    "macro_f1_diff_without_top_org": round(
        float(np.mean([mf(org != top, p) for p in arms["P"]]) - mf(org != top, arms["C6"][0])), 3
    ),
    "extra_correct_incidents": round(float(gain_inc.sum()), 1),
    "share_of_extra_from_top_1_3_10_orgs": [
        round(float(contrib.head(n).sum() / gain_inc.sum()), 3) for n in (1, 3, 10)
    ],
    "orgs_better_worse_equal_by_half_incident": [
        int((contrib > 0.5).sum()),
        int((contrib < -0.5).sum()),
        int((contrib.abs() <= 0.5).sum()),
    ],
}


out["sizes"] = {
    "training_incidents": int(len(pool)),
    "episode_orgs": int(len(epi_orgs)),
    "query_incidents": int(len(Q1)),
    "episode_rows": int(4 * len(Q1)),
    "profile_dim": int(P_pool.shape[1]),
    "n_categories": int(inc["cat"].nunique()),
    "n_entity_types": len(ent),
    "n_base_features": len(feats),
}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "by_deviation"}, indent=1))
print(json.dumps({k: v for k, v in out["by_deviation"].items() if k != "per_org"}, indent=1))
