"""Verify the reported metrics against the included run outputs without training a model."""

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
RV, FT, DV = ROOT / "results" / "revision", ROOT / "results" / "first_test", ROOT / "results" / "development"
REF = json.load(open(ROOT / "results" / "revision_numbers.json"))
L = lambda p: json.load(open(p))
KS = ["0", "5", "10", "20", "50"]
checks = []


def check(name, value, ref, tol=0.006):
    """Record whether a recomputed statistic matches its archived value within tolerance."""
    ok = abs(value - ref) <= tol
    checks.append(ok)
    print(f"{name:58s} {value:9.3f}   paper file {ref:9.3f}   {'ok' if ok else 'MISMATCH'}")


def welch(a, b):
    """Compute a two-sided 95% Welch interval for the difference of two means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else np.inf
    tc = stats.t.ppf(0.975, dof) if np.isfinite(dof) else 1.96
    d = a.mean() - b.mean()
    return d - tc * se, d + tc * se


def macro_f1_cm(cm):
    """Compute macro-F1 from confusion matrices using the classes represented in each sample."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp, fn = cm.sum(-2) - tp, cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    present = (cm.sum(-1) + cm.sum(-2)) > 0
    return 100 * (np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0) * present).sum(-1) / present.sum(-1)


lr = [L(RV / f"epita_lock_full_s{s}.json") for s in range(5)]
lz = [np.load(RV / f"epita_lock_full_s{s}.npz") for s in range(5)]
y, org = lz[0]["y"], lz[0]["org"]
for k in KS:
    v = [r["P"][k]["macro_f1"] for r in lr]
    check(f"locked EpiTA macro-F1, k={k}, mean", float(np.mean(v)), REF["lock"]["EpiTA_rev_ms"][k][0])
    check(f"locked EpiTA macro-F1, k={k}, sd", float(np.std(v, ddof=1)), REF["lock"]["EpiTA_rev_ms"][k][1])
for k in KS[1:]:
    check(f"locked support matching, k={k}", lr[0]["C6"][k]["macro_f1"], REF["lock"]["SM"][k])
d10 = [r["P"]["10"]["macro_f1"] - r["C6"]["10"]["macro_f1"] for r in lr]
check(
    "locked EpiTA - support matching, k=10, mean",
    float(np.mean(d10)),
    REF["lock"]["diff_vs_SM"]["10"]["mean"],
)
lo, hi = welch([r["P"]["10"]["macro_f1"] for r in lr], [r["C6"]["10"]["macro_f1"] for r in lr])
check("  Welch 95% lower", lo, REF["lock"]["diff_vs_SM"]["10"]["welch95"][0])
check("  Welch 95% upper", hi, REF["lock"]["diff_vs_SM"]["10"]["welch95"][1])
orgs, inv = np.unique(org, return_inverse=True)
M = np.zeros((len(orgs), 5, 2, 3, 3))
for i, z in enumerate(lz):
    np.add.at(M, (inv, i, 0, y, z["P_k10"].argmax(1)), 1)
    np.add.at(M, (inv, i, 1, y, lz[0]["C6_k10"]), 1)
rng = np.random.default_rng(20261019)
diffs = []
for _ in range(2000):
    cnt = np.bincount(rng.integers(0, M.shape[0], M.shape[0]), minlength=M.shape[0]).astype(float)
    f = macro_f1_cm(np.tensordot(cnt, M, axes=(0, 0)))
    diffs.append(float((f[:, 0] - f[:, 1]).mean()))
q = np.quantile(diffs, [0.025, 0.975])
check("  bootstrap over organizations, lower", q[0], REF["lock"]["diff_vs_SM"]["10"]["org_boot95"][0])
check("  bootstrap over organizations, upper", q[1], REF["lock"]["diff_vs_SM"]["10"]["org_boot95"][1])
tp = y == 2
rec = np.mean([100 * float((z["P_k10"].argmax(1)[tp] == 2).mean()) for z in lz])
check(
    "locked EpiTA recall of true positives, w=1",
    rec,
    REF["lock"]["k10_precision_recall"]["EpiTA_rev"]["recall_ms"][2][0],
)

devz = [np.load(RV / f"epita_dev{p}_full_s{s}.npz") for p in "AB" for s in range(3)]
Pd = np.concatenate([z["P_k10"] for z in devz])
Yd = np.concatenate([z["y"] for z in devz])
grid = np.round(np.arange(1.0, 5.0001, 0.01), 2)
recd = np.array([float(((Pd * np.array([1.0, 1.0, w])).argmax(1)[Yd == 2] == 2).mean()) for w in grid])
eligible = np.flatnonzero(recd >= 0.803)
if not len(eligible):
    raise ValueError("Development TP recall never reached 80.3% on the specified grid.")
w_fix = float(grid[eligible[0]])
check(
    "weight chosen on development for a recall of 80.3%",
    w_fix,
    REF["lock"]["operating_point_fixed_target"]["w"],
)
mf = [100 * f1_score(y, (z["P_k10"] * np.array([1.0, 1.0, w_fix])).argmax(1), average="macro") for z in lz]
check(
    "  locked EpiTA macro-F1 at this weight",
    float(np.mean(mf)),
    REF["lock"]["operating_point_fixed_target"]["macro_f1_ms"][0],
)
rec = np.mean(
    [100 * float(((z["P_k10"] * np.array([1.0, 1.0, w_fix])).argmax(1)[tp] == 2).mean()) for z in lz]
)
check(
    "  locked EpiTA recall of true positives at this weight",
    rec,
    REF["lock"]["operating_point_fixed_target"]["recall_ms"][2][0],
)

fs = L(FT / "pilot_summary_lock.json")
check("first test EpiTA macro-F1, k=10", fs["mean"]["P"]["10"], REF["lock"]["EpiTA_first_ms"]["10"][0])
check("first test refit, k=50", fs["mean"]["C1"]["50"], REF["lock"]["controls_ms"]["C1"]["50"][0])

runs = [(p, s) for p in "AB" for s in range(3)]
for k in KS[1:]:
    e = [L(RV / f"epita_dev{p}_full_s{s}.json")["P"][k]["macro_f1"] for p, s in runs]
    t = [L(RV / f"tabpfn_dev{p}_s{s}.json")["TabPFN"][k]["macro_f1"] for p, s in runs]
    c = [L(RV / f"epita_dev{p}_counts_only_s{s}.json")["P"][k]["macro_f1"] for p, s in runs]
    check(f"development EpiTA, k={k}", float(np.mean(e)), REF["dev"]["EpiTA_rev_ms"][k][0])
    check(f"development TabPFN-3.5, k={k}", float(np.mean(t)), REF["dev"]["TabPFN_ms"][k][0])
    check(
        f"development counts-only stacker, k={k}",
        float(np.mean(c)),
        REF["dev"]["ablation"]["counts_only"]["ms"][k][0],
    )
print("all checks passed" if all(checks) else f"{checks.count(False)} checks failed")

if not all(checks):
    raise SystemExit(1)
