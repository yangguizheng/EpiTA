"""Summarize the initial locked test and development ablations for tabulation."""

import json
from pathlib import Path

import numpy as np

(Path(__file__).resolve().parents[2] / "work" / "analysis").mkdir(parents=True, exist_ok=True)
R = Path(__file__).resolve().parents[2] / "results"
SEEDS = range(5)
KS = ["0", "5", "10", "20", "50"]
ORDER = ["P", "C6", "C2", "C3", "C5", "C4", "C1"]
NAMES = {
    "P": "EpiTA (ours)",
    "C6": "Support matching",
    "C2": "Prior correction",
    "C3": "Tenant majority",
    "C5": "Neighbor prior",
    "C4": "CatBoost, ordered target statistics",
    "C1": "GBDT refit with tenant ID",
    "hist": "Full history (reference)",
}
arms = {}
for s in SEEDS:
    c = json.load(open(R / "first_test" / f"pilot_controls_lock_s{s}.json"))
    p = json.load(open(R / "first_test" / f"pilot_proto_lock_s{s}.json"))
    for a in ["C1", "C2", "C3", "C4", "C5"]:
        arms.setdefault(a, []).append(c[a])
    for a in ["P", "C6"]:
        arms.setdefault(a, []).append(p[a])
    arms.setdefault("hist", []).append({k: c["hist"] for k in KS})
out = {}
print("% Table: k = 10, macro-F1 mean (sd), per-class F1 BP/FP/TP, per-tenant accuracy")
for a in ORDER + ["hist"]:
    r = [x["10"] for x in arms[a]]
    mf = np.array([x["macro_f1"] for x in r])
    pc = np.array([x["f1_BP_FP_TP"] for x in r])
    acc = np.array([x["acc_per_org_mean"] for x in r])
    out[a] = {
        "k10_macro_mean": mf.mean(),
        "k10_macro_sd": mf.std(ddof=1),
        "k10_class": pc.mean(0).tolist(),
        "k10_tenant_acc": acc.mean(),
        "budget": {k: float(np.mean([x[k]["macro_f1"] for x in arms[a]])) for k in KS},
    }
    print(
        f"{NAMES[a]} & {mf.mean():.2f} $\\pm$ {mf.std(ddof=1):.2f} & {pc.mean(0)[0]:.1f} & {pc.mean(0)[1]:.1f} & "
        f"{pc.mean(0)[2]:.1f} & {acc.mean():.1f} \\\\"
    )
print("% Table: label budget, macro-F1 mean over seeds, k = 0, 5, 10, 20, 50")
for a in ORDER + ["hist"]:
    print(f"{NAMES[a]} & " + " & ".join(f"{out[a]['budget'][k]:.2f}" for k in KS) + " \\\\")
gap = (out["P"]["k10_macro_mean"] - out["C1"]["k10_macro_mean"]) / (
    out["hist"]["k10_macro_mean"] - out["C1"]["k10_macro_mean"]
)
print("share of the refit-to-full-history gap closed at k=10:", round(100 * gap, 1))
summ = json.load(open(R / "first_test" / "pilot_summary_lock.json"))
print(
    "delta per seed",
    summ["primary"]["delta"],
    "welch",
    summ.get("welch_k10"),
    "boot",
    summ["org_bootstrap_k10"],
)
abl = R / "development"
rows = {}
for v in ["full", "no_levels", "no_nbr", "no_base", "k10_only"]:
    vals = []
    for part in "AB":
        for s in range(3):
            f = abl / (f"proto_{part}_s{s}.json" if v == "full" else f"ablation_{v}_{part}_s{s}.json")
            if f.exists():
                vals.append(json.load(open(f))["P"]["10"]["macro_f1"])
    if vals:
        rows[v] = (float(np.mean(vals)), len(vals))
print("% ablation (development group, k = 10, mean over partitions A, B and seeds 0-2):", rows)
out["ablation_dev_k10"] = rows


chk = {}
for k in ["5", "10", "20", "50"]:
    o = [
        json.load(open(R / "development" / f"check_orgval_{p}_s{s}.json"))["P"][k]["macro_f1"]
        for p in "AB"
        for s in range(3)
    ]
    b = [json.load(open(abl / f"proto_{p}_s{s}.json"))["P"][k]["macro_f1"] for p in "AB" for s in range(3)]
    chk[k] = {
        "orgval": float(np.mean(o)),
        "random_rows": float(np.mean(b)),
        "diff_per_run": (np.array(o) - b).round(2).tolist(),
    }
chk["iters_orgval"] = [
    json.load(open(R / "development" / f"check_orgval_{p}_s{s}.json"))["stacker_iters"]
    for p in "AB"
    for s in range(3)
]
chk["iters_random_rows"] = [
    json.load(open(abl / f"proto_{p}_s{s}.json"))["stacker_iters"] for p in "AB" for s in range(3)
]
print("% early-stopping check (development group):", chk)
out["check_orgval_dev"] = chk


def prf(y, pr):
    """Compute class-level precision and recall statistics from a three-class confusion matrix."""
    cm = np.zeros((3, 3))
    np.add.at(cm, (y, pr), 1)
    tp = np.diag(cm)
    return tp / np.maximum(cm.sum(0), 1) * 100, tp / cm.sum(1) * 100, cm


pr_rows = {}
for a in ORDER + ["hist"]:
    P_, R_, CM = [], [], []
    for s in SEEDS:
        z = np.load(
            R / "first_test" / f"pilot_pred_{'proto' if a in ('P', 'C6') else 'controls'}_lock_s{s}.npz"
        )
        pa, ra, cm = prf(z["y"], z[a])
        P_.append(pa)
        R_.append(ra)
        CM.append(cm)
    pr_rows[a] = {
        "precision": np.mean(P_, 0).tolist(),
        "recall": np.mean(R_, 0).tolist(),
        "confusion": np.mean(CM, 0).tolist(),
    }
    print(f"{NAMES[a]} & " + " & ".join(f"{v:.1f}" for v in np.r_[np.mean(P_, 0), np.mean(R_, 0)]) + " \\\\")
out["k10_precision_recall"] = pr_rows
out["gap_closed_k10"] = gap
json.dump(
    out,
    open(Path(__file__).resolve().parents[2] / "work" / "analysis" / "tables_numbers.json", "w"),
    indent=1,
    default=float,
)
