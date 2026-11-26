"""Calculate performance, uncertainty, operating points, ablations and costs from saved experiment outputs."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

N = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("EPITA_RESULTS", N / "results"))
RR, RO, RC = RESULTS / "revision", RESULTS / "first_test", RESULTS / "development"
OUT = f"{N}/work/analysis/revision_numbers.json"
os.makedirs(f"{N}/work/analysis", exist_ok=True)
L = lambda p: json.load(open(p))
KS = ["0", "5", "10", "20", "50"]
K4 = ["5", "10", "20", "50"]
GR = ["BP", "FP", "TP"]
ms = lambda v: [round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)), 3)]
out = {}


def welch(a, b):
    """Compute a two-sided 95% Welch interval for the difference of two means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else np.inf
    tc = stats.t.ppf(0.975, dof) if np.isfinite(dof) else 1.96
    d = a.mean() - b.mean()
    return [round(float(d - tc * se), 3), round(float(d + tc * se), 3)]


def macro_f1_cm(cm):
    """Compute macro-F1 from confusion matrices using the classes represented in each sample."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp, fn = cm.sum(-2) - tp, cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    present = (cm.sum(-1) + cm.sum(-2)) > 0
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return 100 * (f1 * present).sum(-1) / present.sum(-1)


def org_bootstrap(y, org, preds_a, pred_b):
    """Resample whole organizations, preserving paired predictions and their shared incident mix."""
    orgs, inv = np.unique(org, return_inverse=True)
    M = np.zeros((len(orgs), len(preds_a), 2, 3, 3))
    for i, pa in enumerate(preds_a):
        np.add.at(M, (inv, i, 0, y, pa), 1)
        np.add.at(M, (inv, i, 1, y, pred_b), 1)
    rng = np.random.default_rng(20261019)
    diffs = []
    for _ in range(2000):
        cnt = np.bincount(rng.integers(0, M.shape[0], M.shape[0]), minlength=M.shape[0]).astype(float)
        f = macro_f1_cm(np.tensordot(cnt, M, axes=(0, 0)))
        diffs.append(float((f[:, 0] - f[:, 1]).mean()))
    return np.quantile(diffs, [0.025, 0.975]).round(3).tolist()


def prf(y, pr):
    """Compute class-level precision and recall statistics from a three-class confusion matrix."""
    cm = np.zeros((3, 3))
    np.add.at(cm, (y, pr), 1)
    tp = np.diag(cm)
    prec = 100 * tp / np.maximum(cm.sum(0), 1)
    rec = 100 * tp / cm.sum(1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return prec, rec, f1, cm


runs = [(p, s) for p in "AB" for s in range(3)]
rn = [f"{p}_s{s}" for p, s in runs]
dev_rev = {r: L(f"{RR}/epita_dev{r[0]}_full_s{r[1]}.json") for r in runs}
dev_old = {r: L(f"{RC}/proto_{r[0]}_s{r[1]}.json") for r in runs}
dev_ctl = {r: L(f"{RC}/controls_{r[0]}_s{r[1]}.json") for r in runs}
dev = {"runs": rn}
for r in runs:
    for k in K4:
        assert abs(dev_rev[r]["C6"][k]["macro_f1"] - dev_old[r]["C6"][k]["macro_f1"]) < 1e-9, (r, k)
dev["EpiTA_rev"] = {k: [dev_rev[r]["P"][k]["macro_f1"] for r in runs] for k in KS}
dev["EpiTA_rev_ms"] = {k: ms(dev["EpiTA_rev"][k]) for k in KS}
dev["EpiTA_rev_stacker_iters"] = [dev_rev[r]["stacker_iters"] for r in runs]
dev["EpiTA_first"] = {k: [dev_old[r]["P"][k]["macro_f1"] for r in runs] for k in KS}
dev["EpiTA_first_ms"] = {k: ms(dev["EpiTA_first"][k]) for k in KS}
dev["SM"] = {k: [dev_rev[r]["C6"][k]["macro_f1"] for r in runs] for k in KS}
dev["SM_ms"] = {k: ms(dev["SM"][k]) for k in KS}
for c in ["C1", "C2", "C3", "C4", "C5"]:
    dev[c] = {k: [dev_ctl[r][c][k]["macro_f1"] for r in runs] for k in KS}
    dev[c + "_ms"] = {k: ms(dev[c][k]) for k in KS}
dev["hist_ms"] = ms([dev_ctl[r]["hist"]["macro_f1"] for r in runs])
dev["EpiTA_rev_minus_SM"] = {
    k: [round(a - b, 3) for a, b in zip(dev["EpiTA_rev"][k], dev["SM"][k])] for k in K4
}
dev["EpiTA_rev_minus_SM_ms"] = {k: ms(dev["EpiTA_rev_minus_SM"][k]) for k in K4}
dev["EpiTA_rev_minus_C2_ms"] = {k: ms(np.array(dev["EpiTA_rev"][k]) - dev["C2"][k]) for k in K4}
dev["EpiTA_rev_minus_refit"] = {
    k: [round(a - b, 3) for a, b in zip(dev["EpiTA_rev"][k], dev["C1"][k])] for k in K4
}
dev["rev_minus_first"] = {k: ms(np.array(dev["EpiTA_rev"][k]) - dev["EpiTA_first"][k]) for k in KS}
abl = {}
for v in ["no_levels", "no_base", "no_nbr", "k10_only", "counts_only"]:
    J = {r: L(f"{RR}/epita_dev{r[0]}_{v}_s{r[1]}.json") for r in runs}
    vals = {k: [J[r]["P"][k]["macro_f1"] for r in runs] for k in K4}
    dlt = {k: np.array(vals[k]) - np.array(dev["EpiTA_rev"][k]) for k in K4}
    abl[v] = {
        "ms": {k: ms(vals[k]) for k in K4},
        "delta_ms": {k: ms(dlt[k]) for k in K4},
        "n_runs_above_full": {k: int((dlt[k] > 0).sum()) for k in K4},
        "delta_per_run": {k: dlt[k].round(3).tolist() for k in K4},
        "stacker_iters": [J[r]["stacker_iters"] for r in runs],
    }
    if v in ("no_base", "counts_only"):
        abl[v]["minus_SM_n_positive"] = {k: int((np.array(vals[k]) - dev["SM"][k] > 0).sum()) for k in K4}
        abl[v]["minus_SM_per_run"] = {k: (np.array(vals[k]) - dev["SM"][k]).round(3).tolist() for k in K4}
        abl[v]["minus_SM_ms"] = {k: ms(np.array(vals[k]) - dev["SM"][k]) for k in K4}
dev["ablation"] = abl
tab = {r: L(f"{RR}/tabpfn_dev{r[0]}_s{r[1]}.json") for r in runs}
dev["TabPFN"] = {k: [tab[r]["TabPFN"][k]["macro_f1"] for r in runs] for k in K4}
dev["TabPFN_ms"] = {k: ms(dev["TabPFN"][k]) for k in K4}
dev["TabPFN_class_f1"] = {
    k: np.mean([tab[r]["TabPFN"][k]["f1_BP_FP_TP"] for r in runs], 0).round(2).tolist() for k in K4
}
dev["TabPFN_minus_EpiTA_rev"] = {
    k: (np.array(dev["TabPFN"][k]) - dev["EpiTA_rev"][k]).round(3).tolist() for k in K4
}
dev["TabPFN_minus_EpiTA_rev_ms"] = {k: ms(np.array(dev["TabPFN"][k]) - dev["EpiTA_rev"][k]) for k in K4}
dev["TabPFN_minus_SM_ms"] = {k: ms(np.array(dev["TabPFN"][k]) - dev["SM"][k]) for k in K4}
dev["TabPFN_minus_SM"] = {k: (np.array(dev["TabPFN"][k]) - dev["SM"][k]).round(3).tolist() for k in K4}
dev["TabPFN_single_grade_orgs"] = {k: [tab[r]["single_grade_orgs"][k] for r in runs] for k in K4}
dev["TabPFN_constant_feature_orgs"] = {k: [tab[r]["constant_feature_orgs"][k] for r in runs] for k in K4}
dev["TabPFN_minutes_per_run"] = [round(tab[r]["total_s"] / 60, 1) for r in runs]
dev["TabPFN_meta"] = {x: tab[runs[0]][x] for x in ["tabpfn_version", "torch", "weights"]}
dev["EpiTA_rev_class_f1_k10"] = (
    np.mean([dev_rev[r]["P"]["10"]["f1_BP_FP_TP"] for r in runs], 0).round(2).tolist()
)
dev["operating_point"] = L(f"{RR}/operating_point.json")
out["dev"] = dev


SEEDS = range(5)
lr = [L(f"{RR}/epita_lock_full_s{s}.json") for s in SEEDS]
lz = [np.load(f"{RR}/epita_lock_full_s{s}.npz") for s in SEEDS]
oc = [L(f"{RO}/pilot_controls_lock_s{s}.json") for s in SEEDS]
op = [L(f"{RO}/pilot_proto_lock_s{s}.json") for s in SEEDS]
opz = [np.load(f"{RO}/pilot_pred_proto_lock_s{s}.npz") for s in SEEDS]
ocz = [np.load(f"{RO}/pilot_pred_controls_lock_s{s}.npz") for s in SEEDS]
E, y, org = lz[0]["E"], lz[0]["y"], lz[0]["org"]
for z in lz + opz + ocz:
    assert np.array_equal(z["E"], E) and np.array_equal(z["y"], y) and np.array_equal(z["org"], org)
for z in lz:
    for k in K4:
        assert np.array_equal(z[f"C6_k{k}"], lz[0][f"C6_k{k}"])
    assert np.array_equal(z["C6_k10"], opz[0]["C6"]), "support matching differs from the first test"
lock = {"n_E": int(len(E)), "n_orgs": int(len(np.unique(org)))}
lock["EpiTA_rev"] = {k: [r["P"][k]["macro_f1"] for r in lr] for k in KS}
lock["EpiTA_rev_ms"] = {k: ms(lock["EpiTA_rev"][k]) for k in KS}
lock["EpiTA_rev_stacker_iters"] = [r["stacker_iters"] for r in lr]
lock["EpiTA_rev_k10_class_f1_ms"] = [ms(c) for c in zip(*[r["P"]["10"]["f1_BP_FP_TP"] for r in lr])]
lock["EpiTA_rev_k10_acc_ms"] = ms([r["P"]["10"]["acc"] for r in lr])
lock["EpiTA_rev_k10_acc_org_ms"] = ms([r["P"]["10"]["acc_per_org_mean"] for r in lr])
lock["EpiTA_rev_acc_org_ms"] = {k: ms([r["P"][k]["acc_per_org_mean"] for r in lr]) for k in KS}
lock["EpiTA_first_ms"] = {k: ms([r["P"][k]["macro_f1"] for r in op]) for k in KS}
lock["SM"] = {k: lr[0]["C6"][k]["macro_f1"] for k in K4}
for k in K4:
    assert abs(lock["SM"][k] - op[0]["C6"][k]["macro_f1"]) < 1e-9
ctl = {}
for c in ["C1", "C2", "C3", "C4", "C5"]:
    ctl[c] = {k: ms([r[c][k]["macro_f1"] for r in oc]) for k in KS}
ctl["hist"] = ms([r["hist"]["macro_f1"] for r in oc])
lock["controls_ms"] = ctl
lock["diff_vs_SM"] = {}
for k in K4:
    d = [r["P"][k]["macro_f1"] - r["C6"][k]["macro_f1"] for r in lr]
    lock["diff_vs_SM"][k] = {
        "per_seed": np.round(d, 3).tolist(),
        "mean": round(float(np.mean(d)), 3),
        "welch95": welch([r["P"][k]["macro_f1"] for r in lr], [r["C6"][k]["macro_f1"] for r in lr]),
        "org_boot95": org_bootstrap(y, org, [z[f"P_k{k}"].argmax(1) for z in lz], lz[0][f"C6_k{k}"]),
    }
lock["diff_vs_refit"] = {}
for k in K4:
    a = [r["P"][k]["macro_f1"] for r in lr]
    b = [r["C1"][k]["macro_f1"] for r in oc]
    lock["diff_vs_refit"][k] = {
        "per_seed": np.round(np.array(a) - b, 3).tolist(),
        "mean": round(float(np.mean(a) - np.mean(b)), 3),
        "welch95": welch(a, b),
    }
f_rev, f_c1, f_h = np.mean(lock["EpiTA_rev"]["10"]), ctl["C1"]["10"][0], ctl["hist"][0]
lock["gap_closed_k10"] = round(100 * (f_rev - f_c1) / (f_h - f_c1), 2)

PR = {}
for name, preds in [
    ("EpiTA_rev", [z["P_k10"].argmax(1) for z in lz]),
    ("EpiTA_first", [z["P"] for z in opz]),
    ("SM", [lz[0]["C6_k10"]] * 5),
] + [(c, [z[c] for z in ocz]) for c in ["C1", "C2", "C3", "C4", "C5", "hist"]]:
    P_, R_, F_, CM = zip(*[prf(y, p) for p in preds])
    PR[name] = {
        "precision_ms": [ms(c) for c in zip(*P_)],
        "recall_ms": [ms(c) for c in zip(*R_)],
        "f1_ms": [ms(c) for c in zip(*F_)],
        "confusion_mean": np.mean(CM, 0).round(2).tolist(),
        "wrong_as_TP_mean": round(float(np.mean([cm[:2, 2].sum() for cm in CM])), 1),
        "TP_missed_mean": round(float(np.mean([cm[2, :2].sum() for cm in CM])), 1),
        "conf_rownorm_mean": (100 * np.mean([cm / cm.sum(1, keepdims=True) for cm in CM], 0))
        .round(2)
        .tolist(),
    }
lock["k10_precision_recall"] = PR

w_star = out["dev"]["operating_point"]["w_star"]


def at_w(w):
    """Score each seed after multiplying the TP probability by the specified weight."""
    rows = []
    for z in lz:
        pr = (z["P_k10"] * np.array([1.0, 1.0, w])).argmax(1)
        p_, r_, f_, cm = prf(y, pr)
        rows.append({"macro_f1": 100 * f1_score(y, pr, average="macro"), "prec": p_, "rec": r_, "f1": f_})
    return rows


rows = at_w(w_star)
lock["operating_point"] = {
    "w_star": w_star,
    "macro_f1_ms": ms([r["macro_f1"] for r in rows]),
    "precision_ms": [ms(c) for c in zip(*[r["prec"] for r in rows])],
    "recall_ms": [ms(c) for c in zip(*[r["rec"] for r in rows])],
    "f1_ms": [ms(c) for c in zip(*[r["f1"] for r in rows])],
    "minus_SM_ms": ms([r["macro_f1"] - lock["SM"]["10"] for r in rows]),
    "SM_precision_recall": {"precision": PR["SM"]["precision_ms"], "recall": PR["SM"]["recall_ms"]},
}
grid = np.round(np.arange(1.0, 5.0001, 0.05), 2)
curve = []
for w in grid:
    rw = at_w(float(w))
    curve.append(
        {
            "w": float(w),
            "tp_recall": round(float(np.mean([r["rec"][2] for r in rw])), 3),
            "tp_precision": round(float(np.mean([r["prec"][2] for r in rw])), 3),
            "macro_f1": round(float(np.mean([r["macro_f1"] for r in rw])), 3),
        }
    )
lock["tradeoff_curve"] = curve
sm_rec = PR["SM"]["recall_ms"][2][0]
reach = [c for c in curve if c["tp_recall"] >= sm_rec]
lock["tradeoff_first_point_reaching_SM_tp_recall"] = reach[0] if reach else None


devz = [np.load(f"{RR}/epita_dev{r[0]}_full_s{r[1]}.npz") for r in runs]
Pd = np.concatenate([z["P_k10"] for z in devz])
Yd = np.concatenate([z["y"] for z in devz])
gridf = np.round(np.arange(1.0, 5.0001, 0.01), 2)
recd = np.array([float(((Pd * np.array([1.0, 1.0, w])).argmax(1)[Yd == 2] == 2).mean()) for w in gridf])
w_fix = float(gridf[np.argmax(recd >= 0.803)])
rows = at_w(w_fix)
preds_fix = [(z["P_k10"] * np.array([1.0, 1.0, w_fix])).argmax(1) for z in lz]
lock["operating_point_fixed_target"] = {
    "target_tp_recall": 80.3,
    "w": w_fix,
    "dev_tp_recall_at_w": round(100 * float(recd[np.argmax(recd >= 0.803)]), 3),
    "macro_f1_ms": ms([r["macro_f1"] for r in rows]),
    "precision_ms": [ms(c) for c in zip(*[r["prec"] for r in rows])],
    "recall_ms": [ms(c) for c in zip(*[r["rec"] for r in rows])],
    "f1_ms": [ms(c) for c in zip(*[r["f1"] for r in rows])],
    "minus_SM_per_seed": np.round([r["macro_f1"] - lock["SM"]["10"] for r in rows], 3).tolist(),
    "minus_SM_welch95": welch([r["macro_f1"] for r in rows], [lock["SM"]["10"]] * 5),
    "minus_SM_org_boot95": org_bootstrap(y, org, preds_fix, lz[0]["C6_k10"]),
}

okP = np.array([z["P_k10"].argmax(1) == y for z in lz])
okS = lz[0]["C6_k10"] == y
orgs, inv = np.unique(org, return_inverse=True)
nE = np.bincount(inv)
gP = np.bincount(inv, weights=okP.mean(0))
gS = np.bincount(inv, weights=okS.astype(float))
diff = gP - gS
accdiff = 100 * diff / nE
inc = pd.read_parquet(
    f"{N}/data/incidents.parquet",
    columns=["OrgId", "grade", "ts_first", "det", "title", "cat", "n_alerts", "n_rows"],
)
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
split = L(f"{N}/data/org_split.json")
is_new = inc["OrgId"].isin(set(split["lock"])).values
d_ = inc[is_new].sort_values("ts_first", kind="stable")
rank = d_.groupby("OrgId").cumcount()
half = d_["OrgId"].map(d_["OrgId"].value_counts()) // 2
first = rank.values < half.values
H, rH = d_[first], rank[first]
assert set(E.tolist()) == set(d_.index[~first].tolist())
S10 = H[rH.values < 10]
Ed = inc.loc[E]
seen = {lvl: S10.groupby("OrgId")[lvl].apply(set).to_dict() for lvl in ["title", "det", "cat"]}
match = {
    lvl: np.array([v in seen[lvl].get(o, set()) for o, v in zip(org, Ed[lvl].values)])
    for lvl in ["title", "det", "cat"]
}
level = np.where(match["title"], 0, np.where(match["det"], 1, np.where(match["cat"], 2, 3)))
cov = np.bincount(inv, weights=match["title"].astype(float)) / nE
pool_prior = np.bincount(inc.loc[~is_new, "y"], minlength=3) / (~is_new).sum()
mixH = (
    pd.crosstab(H["OrgId"], H["y"], normalize="index")
    .reindex(columns=[0, 1, 2], fill_value=0)
    .loc[orgs]
    .values
)
tvd = 0.5 * np.abs(mixH - pool_prior).sum(1)
cls = np.where(diff > 0.5, "better", np.where(diff < -0.5, "worse", "tie"))
po = {}
for c in ["better", "worse", "tie"]:
    m = cls == c
    po[c] = {
        "n_orgs": int(m.sum()),
        "incidents_net": round(float(diff[m].sum()), 1),
        "median_eval_incidents": float(np.median(nE[m])),
        "median_title_cov": round(float(np.median(cov[m])), 3),
        "median_acc_SM": round(float(np.median(100 * gS[m] / nE[m])), 1),
        "median_accdiff": round(float(np.median(accdiff[m])), 2),
        "mean_accdiff": round(float(accdiff[m].mean()), 2),
        "median_tvd": round(float(np.median(tvd[m])), 3),
    }
rng = np.random.default_rng(0)
bs = [accdiff[rng.integers(0, len(accdiff), len(accdiff))].mean() for _ in range(2000)]
q3 = pd.qcut(tvd, 3, labels=False)
lock["per_org"] = {
    "classes_half_incident": po,
    "strict": {
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "equal": int((diff == 0).sum()),
    },
    "mean_accdiff": round(float(accdiff.mean()), 2),
    "mean_accdiff_boot95": np.percentile(bs, [2.5, 97.5]).round(2).tolist(),
    "median_accdiff": round(float(np.median(accdiff)), 2),
    "worse_lost_incidents_q10_50_90": np.quantile(diff[cls == "worse"], [0.1, 0.5, 0.9]).round(1).tolist()
    if (cls == "worse").any()
    else None,
    "coverage_median": round(float(np.median(cov)), 4),
    "coverage_halves": {
        nm: {
            "n": int(m.sum()),
            "better": int(((cls == "better") & m).sum()),
            "worse": int(((cls == "worse") & m).sum()),
            "tie": int(((cls == "tie") & m).sum()),
            "mean_accdiff": round(float(accdiff[m].mean()), 2),
        }
        for nm, m in [("below", cov < np.median(cov)), ("at_or_above", cov >= np.median(cov))]
    },
    "tvd_tertiles": {
        str(t): {
            "tvd_range": [round(float(tvd[q3 == t].min()), 3), round(float(tvd[q3 == t].max()), 3)],
            "n": int((q3 == t).sum()),
            "better": int(((cls == "better") & (q3 == t)).sum()),
            "worse": int(((cls == "worse") & (q3 == t)).sum()),
            "tie": int(((cls == "tie") & (q3 == t)).sum()),
            "mean_accdiff": round(float(accdiff[q3 == t].mean()), 2),
            "pooled_acc_EpiTA": round(100 * float(gP[q3 == t].sum() / nE[q3 == t].sum()), 2),
            "pooled_acc_SM": round(100 * float(gS[q3 == t].sum() / nE[q3 == t].sum()), 2),
            "median_majority_share": round(float(np.median(mixH[q3 == t].max(1))), 3),
        }
        for t in range(3)
    },
    "arrays": {
        "org": orgs.tolist(),
        "n_eval": nE.tolist(),
        "title_cov": cov.round(5).tolist(),
        "acc_EpiTA": (gP / nE).round(5).tolist(),
        "acc_SM": (gS / nE).round(5).tolist(),
        "tvd": tvd.round(5).tolist(),
    },
}
top = int(orgs[np.argmax(diff)])
keep = org != top
lock["concentration_record_only"] = {
    "top_org": top,
    "top_org_n_eval": int(nE[np.argmax(diff)]),
    "top_org_net_incidents": round(float(diff.max()), 1),
    "lead_k10_without_top": round(
        float(
            np.mean([100 * f1_score(y[keep], z["P_k10"].argmax(1)[keep], average="macro") for z in lz])
            - 100 * f1_score(y[keep], lz[0]["C6_k10"][keep], average="macro")
        ),
        3,
    ),
}

names = ["title", "detector", "category", "none"]
lock["levels"] = {
    nm: {
        "share": round(float((level == j).mean()), 5),
        "n": int((level == j).sum()),
        "acc_EpiTA_per_seed": (100 * okP[:, level == j].mean(1)).round(3).tolist(),
        "acc_SM": round(float(100 * okS[level == j].mean()), 3),
    }
    for j, nm in enumerate(names)
}
mt = match["title"]
lock["title_matched"] = {
    "share": round(float(mt.mean()), 5),
    "acc_EpiTA_matched_per_seed": (100 * okP[:, mt].mean(1)).round(2).tolist(),
    "acc_SM_matched": round(float(100 * okS[mt].mean()), 2),
    "acc_EpiTA_unmatched_per_seed": (100 * okP[:, ~mt].mean(1)).round(2).tolist(),
    "acc_SM_unmatched": round(float(100 * okS[~mt].mean()), 2),
}
med = float(np.median(cov))
lock["coverage_gain"] = {
    "median_title_coverage": med,
    "gain_below_median": round(float(accdiff[cov < med].mean()), 2),
    "gain_at_or_above_median": round(float(accdiff[cov >= med].mean()), 2),
}
catonly = level == 2
lock["category_only"] = {
    "n": int(catonly.sum()),
    "EpiTA_right_SM_wrong_per_seed": [int((catonly & okP[s] & ~okS).sum()) for s in SEEDS],
    "EpiTA_wrong_SM_right_per_seed": [int((catonly & ~okP[s] & okS).sum()) for s in SEEDS],
}

acc_org = {"EpiTA_rev": gP / nE, "SM": gS / nE}
for c in ["C2", "C1"]:
    acc_org[c] = np.mean([np.bincount(inv, weights=(z[c] == y).astype(float)) / nE for z in ocz], 0)
lock["acc_per_org_median"] = {a: round(100 * float(np.median(v)), 2) for a, v in acc_org.items()}
lock["acc_per_org_mean"] = {a: round(100 * float(np.mean(v)), 2) for a, v in acc_org.items()}
lock["acc_per_org_arrays"] = {a: v.round(5).tolist() for a, v in acc_org.items()}

q = inc.loc[E, ["OrgId", "cat", "det", "title"]]
sp = inc.loc[S10.index, ["OrgId", "cat", "det", "title", "y"]]
prior = pool_prior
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
assert np.array_equal(catonly, (F["title"].sum(1) == 0) & (F["det"].sum(1) == 0) & (F["cat"].sum(1) > 0))
fix = catonly & okP.all(0) & ~okS
nE_org = pd.Series(org).value_counts()
ocnt = pd.Series(org[fix]).value_counts()
by_size = sorted(ocnt.index, key=lambda o: (nE_org[o], o))
o_ex = int(by_size[len(by_size) // 2])
i = int(np.where(fix & (org == o_ex))[0][0])
ex_nbr = None
ex = {
    "n_orgs_with_fix": int(len(ocnt)),
    "org": o_ex,
    "eval_index": i,
    "incident_row": int(E[i]),
    "category": str(Ed["cat"].values[i]),
    "grade": GR[y[i]],
    "org_n_incidents": int((inc["OrgId"] == o_ex).sum()),
    "counts": {n: F[n][i].tolist() for n in F},
    "smoothed": {n: ((F[n][i] + prior) / (F[n][i].sum() + 1)).round(3).tolist() for n in F},
    "pred_EpiTA_rev": [GR[z["P_k10"].argmax(1)[i]] for z in lz],
    "pred_SM": GR[lz[0]["C6_k10"][i]],
    "pred_first_test_EpiTA": [GR[z["P"][i]] for z in opz],
    "pred_controls": {c: [GR[z[c][i]] for z in ocz] for c in ["C1", "C2", "C3", "C4", "C5", "hist"]},
    "same_as_first_version_example": bool(o_ex == 569),
}
lock["example"] = ex

T = [r["timing"] for r in lr]
med_t = {k: float(np.median([t[k] for t in T])) for k in T[0] if isinstance(T[0][k], (int, float))}
nEl = T[0]["n_E"]
med_t["train_total_s"] = float(
    np.median(
        [
            t["train_base_crossfit_s"]
            + t["train_base_full_s"]
            + t["train_profiles_s"]
            + t["train_episodes_s"]
            + t["train_stacker_s"]
            for t in T
        ]
    )
)
med_t["EpiTA_infer_ms_per_1000"] = float(
    np.median(
        [
            1000
            * (t["infer_base_E_s"] + t["infer_k10_episode_features_s"] + t["infer_k10_stacker_s"])
            / nEl
            * 1000
            for t in T
        ]
    )
)
med_t["SM_infer_ms_per_1000"] = float(
    np.median([1000 * t["infer_k10_support_matching_s"] / nEl * 1000 for t in T])
)
med_t["EpiTA_infer_total_s_median_of_runs"] = float(
    np.median([t["infer_base_E_s"] + t["infer_k10_episode_features_s"] + t["infer_k10_stacker_s"] for t in T])
)
med_t["onboard_ms_per_org"] = float(
    np.median([1000 * t["onboard_profiles_and_neighbors_all_new_orgs_s"] / T[0]["n_new_orgs"] for t in T])
)
lock["timing_median"] = {k: round(v, 3) for k, v in med_t.items()}


def maj_from(idx):
    """Compute the majority class per organization using only the supplied incident indices."""
    cnt = pd.crosstab(inc.loc[idx, "OrgId"], inc.loc[idx, "y"]).reindex(columns=[0, 1, 2], fill_value=0)
    m = {o: int(np.argmax(cnt.loc[o].values)) for o in orgs}
    pr = np.array([m[o] for o in org])
    p_, r_, f_, cm = prf(y, pr)
    return {
        "macro_f1": round(100 * float(f1_score(y, pr, average="macro")), 2),
        "f1": f_.round(1).tolist(),
        "acc": round(100 * float((pr == y).mean()), 2),
        "acc_org": round(100 * float((np.bincount(inv, weights=(pr == y).astype(float)) / nE).mean()), 2),
        "precision": p_.round(1).tolist(),
        "recall": r_.round(1).tolist(),
    }


lock["majority_oracle_all_history"] = maj_from(H.index.append(pd.Index(E)))
lock["majority_onboarding_period"] = maj_from(H.index)
out["lock"] = lock
out["first_test_summary"] = L(f"{RO}/pilot_summary_lock.json")
json.dump(out, open(OUT, "w"), indent=1, default=float)
dig = {
    "dev EpiTA_rev": dev["EpiTA_rev_ms"],
    "dev EpiTA_first": dev["EpiTA_first_ms"],
    "dev SM": dev["SM_ms"],
    "dev TabPFN": dev["TabPFN_ms"],
    "dev TabPFN-EpiTA_rev": dev["TabPFN_minus_EpiTA_rev_ms"],
    "dev ablation deltas": {v: abl[v]["delta_ms"] for v in abl},
    "operating point": dev["operating_point"]["w_star"],
    "lock EpiTA_rev": lock["EpiTA_rev_ms"],
    "lock diff vs SM": lock["diff_vs_SM"],
    "lock diff vs refit": lock["diff_vs_refit"],
    "lock op point": {k: lock["operating_point"][k] for k in ["macro_f1_ms", "recall_ms", "minus_SM_ms"]},
    "per_org": {
        k: lock["per_org"][k]
        for k in ["classes_half_incident", "mean_accdiff", "mean_accdiff_boot95", "median_accdiff"]
    },
    "timing": lock["timing_median"],
    "example org": ex["org"],
}
print(json.dumps(dig, indent=1, default=float))
