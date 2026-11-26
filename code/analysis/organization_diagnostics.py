"""Compare organization-level case mix, majority references and support-matching accuracy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

C = Path(__file__).resolve().parents[2]
split = json.load(open(f"{C}/data/org_split.json"))
inc = pd.read_parquet(
    f"{C}/data/incidents.parquet", columns=["OrgId", "grade", "ts_first", "det", "title", "cat"]
)
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
lock, dev = set(split["lock"]), set(split["dev"])


def split_HE(orgs):
    """Split each organization chronologically into onboarding and evaluation periods."""
    sub = inc[inc["OrgId"].isin(orgs)]
    o = sub.sort_values("ts_first", kind="stable")
    rank = o.groupby("OrgId").cumcount()
    half = o["OrgId"].map(o["OrgId"].value_counts()) // 2
    first = rank.values < half.values
    return o.index[first], o.index[~first], rank[first]


def scores(yt, pr, org):
    """Compute incident-level and organization-level metrics for a prediction vector."""
    acc_org = pd.Series(pr == yt).groupby(org).mean().mean()
    return dict(
        macro_f1=round(100 * f1_score(yt, pr, average="macro"), 2),
        f1=(100 * f1_score(yt, pr, average=None, labels=[0, 1, 2])).round(1).tolist(),
        acc=round(100 * accuracy_score(yt, pr), 2),
        acc_org=round(100 * acc_org, 2),
    )


def majority_from(idx, target_orgs):
    """Map each target organization to the majority label among selected incidents."""
    cnt = pd.crosstab(inc.loc[idx, "OrgId"], inc.loc[idx, "y"]).reindex(columns=[0, 1, 2], fill_value=0)
    return {o: int(np.argmax(cnt.loc[o].values)) for o in target_orgs}


def support_matching(H, E, rank_H, k):
    """Back off from title to detector, category and organization until a labeled match is found."""
    sup = H[rank_H.values < k]
    sp = inc.loc[sup, ["OrgId", "cat", "det", "title", "y"]]
    q = inc.loc[E, ["OrgId", "cat", "det", "title"]]
    pr = np.full(len(E), -1)
    for key in (["OrgId", "title"], ["OrgId", "det"], ["OrgId", "cat"], ["OrgId"]):
        cnt = pd.crosstab([sp[c] for c in key], sp["y"]).reindex(columns=[0, 1, 2], fill_value=0)
        cnt.columns = ["n0", "n1", "n2"]
        j = q[key].join(cnt, on=key)[["n0", "n1", "n2"]].fillna(0).values
        fill = (pr < 0) & (j.sum(1) > 0)
        pr[fill] = j[fill].argmax(1)
    assert (pr >= 0).all()
    return pr


def tenant_majority(H, E, rank_H, k):
    """Predict each organization’s most common observed support label."""
    sup = H[rank_H.values < k]
    m = majority_from(sup, inc.loc[E, "OrgId"].unique())
    return inc.loc[E, "OrgId"].map(m).values


out = {}

H, E, rank_H = split_HE(lock)
yE, oE = inc.loc[E, "y"].values, inc.loc[E, "OrgId"].values
orgsE = np.unique(oE)
for name, idx in [("maj_all_HuE", H.append(E)), ("maj_E_only", E), ("maj_H_onboarding", H)]:
    m = majority_from(idx, orgsE)
    out[name] = scores(yE, np.array([m[o] for o in oE]), oE)

out["SM_lock_k10_check"] = scores(yE, support_matching(H, E, rank_H, 10), oE)
out["TM_lock_k10_check"] = scores(yE, tenant_majority(H, E, rank_H, 10), oE)
n_lock_E = len(E)


corr_P, corr_S = [], []
for s in range(5):
    z = np.load(f"{C}/results/first_test/pilot_pred_proto_lock_s{s}.npz")
    assert (z["y"] == yE).all() and (z["org"] == oE).all() and (z["E"] == np.array(E)).all()
    corr_P.append(z["P"] == z["y"])
    corr_S.append(z["C6"] == z["y"])
cP = np.mean(corr_P, 0)
cS = corr_S[0].astype(float)
df = pd.DataFrame({"org": oE, "dP": cP, "dS": cS})
g = df.groupby("org").agg(n=("dP", "size"), P=("dP", "sum"), S=("dS", "sum"))
g["diff"] = g["P"] - g["S"]
g["accdiff"] = 100 * g["diff"] / g["n"]

sup10 = H[rank_H.values < 10]
st = set(map(tuple, inc.loc[sup10, ["OrgId", "title"]].values))
qe = inc.loc[E, ["OrgId", "title"]]
covered = np.array([(a, b) in st for a, b in qe.values])
g["cov"] = pd.Series(covered).groupby(oE).mean().values
g["acc_S"] = 100 * g["S"] / g["n"]

pool_prior = (
    np.bincount(inc.loc[~inc["OrgId"].isin(lock), "y"], minlength=3) / (~inc["OrgId"].isin(lock)).sum()
)
mixH = pd.crosstab(inc.loc[H, "OrgId"], inc.loc[H, "y"], normalize="index").reindex(
    columns=[0, 1, 2], fill_value=0
)
g["tvd"] = 0.5 * np.abs(mixH.loc[g.index].values - pool_prior).sum(1)
g["maxshare"] = mixH.loc[g.index].values.max(1)
g["cls"] = np.where(g["diff"] > 0.5, "better", np.where(g["diff"] < -0.5, "worse", "tie"))
summ = {}
for c in ["better", "worse", "tie"]:
    h = g[g["cls"] == c]
    summ[c] = dict(
        n_orgs=int(len(h)),
        incidents_gain=round(float(h["diff"].sum()), 1),
        median_n=float(h["n"].median()),
        median_cov=round(float(h["cov"].median()), 3),
        median_accS=round(float(h["acc_S"].median()), 1),
        median_accdiff=round(float(h["accdiff"].median()), 2),
        mean_accdiff=round(float(h["accdiff"].mean()), 2),
        median_tvd=round(float(h["tvd"].median()), 3),
        median_maxshare=round(float(h["maxshare"].median()), 3),
    )
out["win_tie_loss_half_incident"] = summ
out["strict_counts"] = dict(
    better=int((g["diff"] > 0).sum()), worse=int((g["diff"] < 0).sum()), equal=int((g["diff"] == 0).sum())
)
out["mean_accdiff_all"] = round(float(g["accdiff"].mean()), 2)
out["median_accdiff_all"] = round(float(g["accdiff"].median()), 2)

w = g[g["cls"] == "worse"]
out["worse_accdiff_quantiles"] = w["accdiff"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
out["worse_lost_incidents_quantiles"] = w["diff"].quantile([0.1, 0.5, 0.9]).round(1).tolist()
b = g[g["cls"] == "better"]
out["better_accdiff_quantiles"] = b["accdiff"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()

med = g["cov"].median()
for nm, h in [("cov_below_median", g[g["cov"] < med]), ("cov_at_or_above", g[g["cov"] >= med])]:
    out[nm] = dict(
        n=int(len(h)),
        better=int((h["cls"] == "better").sum()),
        worse=int((h["cls"] == "worse").sum()),
        tie=int((h["cls"] == "tie").sum()),
        mean_accdiff=round(float(h["accdiff"].mean()), 2),
    )
q = pd.qcut(g["tvd"], 3, labels=["low", "mid", "high"])
for lv in ["low", "mid", "high"]:
    h = g[q == lv]
    out[f"tvd_{lv}"] = dict(
        n=int(len(h)),
        tvd_range=[round(float(h["tvd"].min()), 3), round(float(h["tvd"].max()), 3)],
        better=int((h["cls"] == "better").sum()),
        worse=int((h["cls"] == "worse").sum()),
        tie=int((h["cls"] == "tie").sum()),
        mean_accdiff=round(float(h["accdiff"].mean()), 2),
        pooled_acc_P=round(100 * float(h["P"].sum() / h["n"].sum()), 2),
        pooled_acc_S=round(100 * float(h["S"].sum() / h["n"].sum()), 2),
    )

rng = np.random.default_rng(0)
vals = g["accdiff"].values
bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(2000)]
out["orgweighted_accdiff_boot95"] = np.percentile(bs, [2.5, 97.5]).round(2).tolist()
from scipy.stats import binomtest, wilcoxon

out["wilcoxon_p_accdiff"] = float(wilcoxon(vals[vals != 0]).pvalue)
out["sign_test_p_half_incident"] = float(
    binomtest(summ["better"]["n_orgs"], summ["better"]["n_orgs"] + summ["worse"]["n_orgs"]).pvalue
)

top = g["diff"].idxmax()
out["top_org"] = dict(org=int(top), n=int(g.loc[top, "n"]), diff=round(float(g.loc[top, "diff"]), 1))
keep = oE != top
mP = np.mean(
    [
        f1_score(
            yE[keep],
            np.load(f"{C}/results/first_test/pilot_pred_proto_lock_s{s}.npz")["P"][keep],
            average="macro",
        )
        for s in range(5)
    ]
)
mS = f1_score(
    yE[keep], np.load(f"{C}/results/first_test/pilot_pred_proto_lock_s0.npz")["C6"][keep], average="macro"
)
out["lead_without_top_org"] = round(100 * (mP - mS), 2)


Hd, Ed, rHd = split_HE(dev)
yd, od = inc.loc[Ed, "y"].values, inc.loc[Ed, "OrgId"].values
for k in [5, 10, 20, 50]:
    out[f"SM_dev924_k{k}"] = scores(yd, support_matching(Hd, Ed, rHd, k), od)["macro_f1"]
    out[f"SM_lock_k{k}"] = scores(yE, support_matching(H, E, rank_H, k), oE)["macro_f1"]
    out[f"TM_dev924_k{k}"] = scores(yd, tenant_majority(Hd, Ed, rHd, k), od)["macro_f1"]
    out[f"TM_lock_k{k}"] = scores(yE, tenant_majority(H, E, rank_H, k), oE)["macro_f1"]

allorgs = np.array(sorted(lock | dev))
Ha, Ea, rHa = split_HE(set(allorgs))
pa = support_matching(Ha, Ea, rHa, 10)
ya, oa = inc.loc[Ea, "y"].values, inc.loc[Ea, "OrgId"].values
rng = np.random.default_rng(1)
vals = []
for _ in range(1000):
    pick = set(rng.choice(allorgs, 313, replace=False).tolist())
    m = np.isin(oa, list(pick))
    vals.append(100 * f1_score(ya[m], pa[m], average="macro"))
vals = np.array(vals)
out["SM_k10_random313_quantiles"] = np.percentile(vals, [2.5, 10, 50, 90, 97.5]).round(2).tolist()
out["SM_k10_locked_percentile"] = round(float((vals < 80.586).mean() * 100), 1)

for nm, (h, e, r) in [("dev924", (Hd, Ed, rHd)), ("lock313", (H, E, rank_H))]:
    s10 = h[r.values < 10]
    stt = set(map(tuple, inc.loc[s10, ["OrgId", "title"]].values))
    qq = inc.loc[e, ["OrgId", "title"]]
    cov = np.mean([(a, b) in stt for a, b in qq.values])
    ye = inc.loc[e, "y"].values
    sizes = inc.loc[e, "OrgId"].value_counts()
    out[f"desc_{nm}"] = dict(
        n_E=int(len(e)),
        title_cov_k10=round(float(cov) * 100, 1),
        grade_mix_E=(np.bincount(ye, minlength=3) / len(ye) * 100).round(1).tolist(),
        top10_share_E=round(float(sizes.iloc[:10].sum() / len(e)) * 100, 1),
        median_E_per_org=float(sizes.median()),
    )
print(json.dumps(out, indent=1))
