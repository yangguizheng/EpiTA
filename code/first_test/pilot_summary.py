"""Aggregate predictions across seeds and compute organization-level paired confidence intervals."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

N = Path(__file__).resolve().parents[2]
(N / "work/results/first_test").mkdir(parents=True, exist_ok=True)
R = f"{N}/work/results/first_test"
newset = sys.argv[1]
SEEDS = [int(x) for x in sys.argv[2].split(",")]
KS = ["0", "5", "10", "20", "50"]
CTRL = ["C1", "C2", "C3", "C4", "C5", "C6"]
arms = {}
for s in SEEDS:
    c = json.load(open(f"{R}/pilot_controls_{newset}_s{s}.json"))
    p = json.load(open(f"{R}/pilot_proto_{newset}_s{s}.json"))
    for a in ["C1", "C2", "C3", "C4", "C5"]:
        arms.setdefault(a, {})[s] = {k: c[a][k]["macro_f1"] for k in KS}
    for a in ["P", "C6"]:
        arms.setdefault(a, {})[s] = {k: p[a][k]["macro_f1"] for k in KS}
    arms.setdefault("hist", {})[s] = {k: c["hist"]["macro_f1"] for k in KS}
mean = {a: {k: float(np.mean([arms[a][s][k] for s in SEEDS])) for k in KS} for a in arms}
out = {"newset": newset, "seeds": SEEDS, "mean": mean}
best = max(CTRL, key=lambda a: mean[a]["10"])
delta = {s: arms["P"][s]["10"] - arms[best][s]["10"] for s in SEEDS}
md = float(np.mean(list(delta.values())))
out["primary"] = {
    "strongest_control": best,
    "delta": delta,
    "mean_delta": md,
    "passes": md >= 1 and all(d > 0 for d in delta.values()),
}
out["secondary"] = {}
for k in ["5", "20"]:
    bk = max(CTRL, key=lambda a: mean[a][k])
    out["secondary"][k] = {
        "strongest_control": bk,
        "P_mean": mean["P"][k],
        "control_mean": mean[bk][k],
        "passes": mean["P"][k] > mean[bk][k],
    }
out["passes"] = out["primary"]["passes"] and all(v["passes"] for v in out["secondary"].values())

if len(SEEDS) > 1:
    a, b = np.array([arms["P"][s]["10"] for s in SEEDS]), np.array([arms[best][s]["10"] for s in SEEDS])
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else np.inf
    d = a.mean() - b.mean()
    tc = stats.t.ppf(0.975, dof) if np.isfinite(dof) else 1.96
    out["welch_k10"] = {"diff": float(d), "df": float(dof), "ci95": [float(d - tc * se), float(d + tc * se)]}

M = None
for i, s in enumerate(SEEDS):
    pc = np.load(f"{R}/pilot_pred_controls_{newset}_s{s}.npz")
    pp = np.load(f"{R}/pilot_pred_proto_{newset}_s{s}.npz")

    assert (
        len(pc["E"]) == len(pp["E"])
        and np.array_equal(pc["y"], pp["y"])
        and np.array_equal(pc["org"], pp["org"])
    )
    y, org = pp["y"], pp["org"]
    orgs, inv = np.unique(org, return_inverse=True)
    pb = pp[best] if best in ("P", "C6") else pc[best]
    if M is None:
        M = np.zeros((len(orgs), len(SEEDS), 2, 3, 3))
    for j, pred in enumerate([pp["P"], pb]):
        np.add.at(M, (inv, i, j, y, pred), 1)


def macro_f1(cm):
    """Compute pooled macro-F1 from confusion matrices after resampling organizations."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp, fn = cm.sum(-2) - tp, cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    present = (cm.sum(-1) + cm.sum(-2)) > 0
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return 100 * (f1 * present).sum(-1) / present.sum(-1)


full = macro_f1(M.sum(0))
out["bootstrap_check_full_sample"] = {"P": full[:, 0].round(3).tolist(), best: full[:, 1].round(3).tolist()}
rng = np.random.default_rng(20261019)
diffs = []
for _ in range(2000):
    cnt = np.bincount(rng.integers(0, M.shape[0], M.shape[0]), minlength=M.shape[0]).astype(float)
    f = macro_f1(np.tensordot(cnt, M, axes=(0, 0)))
    diffs.append(float((f[:, 0] - f[:, 1]).mean()))
out["org_bootstrap_k10"] = {
    "ci95": np.quantile(diffs, [0.025, 0.975]).round(3).tolist(),
    "n_orgs": int(M.shape[0]),
}
print(f"== {newset}, seeds {SEEDS}")
for a in ["hist", "P"] + CTRL:
    print(
        f"{a:5s} k=0/5/10/20/50 mean",
        [round(mean[a][k], 2) for k in KS],
        "| k10 seeds",
        [round(arms[a][s]["10"], 2) for s in SEEDS],
    )
print(
    "primary k=10: strongest",
    best,
    "| delta",
    {s: round(d, 2) for s, d in delta.items()},
    "mean",
    round(md, 2),
    "| passes",
    out["primary"]["passes"],
)
for k, v in out["secondary"].items():
    print(
        f"secondary k={k}: P {v['P_mean']:.2f} vs {v['strongest_control']} {v['control_mean']:.2f} | passes {v['passes']}"
    )
print(
    "report only:",
    {k: out[k] for k in ["welch_k10", "org_bootstrap_k10", "bootstrap_check_full_sample"] if k in out},
)
print("PASSES:", out["passes"])
with open(f"{R}/pilot_summary_{newset}.json", "w") as fh:
    json.dump(out, fh, indent=1)
