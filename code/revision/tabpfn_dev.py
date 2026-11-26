"""Evaluate TabPFN using each development organization’s labeled support incidents as context."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

C = Path(__file__).resolve().parents[2]
WEIGHTS = f"{C}/weights/tabpfn-v3.5-20260909.safetensors"
KS = [5, 10, 20, 50]
ap = argparse.ArgumentParser()
ap.add_argument("--partition", choices=["A", "B"], required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()
s = args.seed
OUT = f"{C}/work/dry" if args.dry else f"{C}/work/results/revision"
os.makedirs(OUT, exist_ok=True)
tag = f"dev{args.partition}_s{s}"
t0 = time.time()
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)

import tabpfn  # noqa: E402
import torch  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.errors import TabPFNValidationError  # noqa: E402

split = json.load(open(f"{C}/data/org_split.json"))
inc = pd.read_parquet(f"{C}/data/incidents.parquet")
inc = inc[~inc["OrgId"].isin(set(split["lock"]))].copy()
inc["y"] = inc["grade"].map({"BenignPositive": 0, "FalsePositive": 1, "TruePositive": 2}).astype(int)
dev = np.array(sorted(split["dev"]))
if args.dry:
    keep = set(
        np.random.default_rng(99)
        .choice(inc["OrgId"].unique(), size=inc["OrgId"].nunique() // 20, replace=False)
        .tolist()
    ) | set(dev[::20].tolist())
    inc = inc[inc["OrgId"].isin(keep)].copy()
    dev = np.array(sorted(set(dev) & keep))
inc = inc.reset_index(drop=True)
new = set(np.random.default_rng([s, 7 if args.partition == "A" else 8]).permutation(dev)[s::5].tolist())
is_new = inc["OrgId"].isin(new).values
feats = [
    c
    for c in inc.columns
    if c not in ("OrgId", "IncidentId", "grade", "y", "ts_first", "det", "title", "cat")
]
assert len(feats) == 139, len(feats)


def halves(idx):
    """Split incidents within each organization at the chronological midpoint and retain support ranks."""
    o = inc.loc[idx].sort_values("ts_first", kind="stable")
    rank = o.groupby("OrgId").cumcount()
    half = o["OrgId"].map(o["OrgId"].value_counts()) // 2
    first = rank.values < half.values
    return o.index[first], o.index[~first], rank.loc[o.index[first]]


H, E, rank_H = halves(inc.index[is_new])
yE, oE = inc.loc[E, "y"].values, inc.loc[E, "OrgId"].values
CATS = ["det", "title", "cat"]
clf = TabPFNClassifier(
    model_path=WEIGHTS,
    device="cuda",
    random_state=s,
    categorical_features_indices=[len(feats) + i for i in range(len(CATS))],
)


def design(ctx_idx, qry_idx):
    """Encode context and query identifiers using the category vocabulary of the labeled support set."""
    Xc = inc.loc[ctx_idx, feats].to_numpy(dtype=np.float64)
    Xq = inc.loc[qry_idx, feats].to_numpy(dtype=np.float64)
    cc, cq = [], []
    for c in CATS:
        codes = {}
        for v in inc.loc[ctx_idx, c].values:
            codes.setdefault(v, len(codes))
        cc.append(np.array([codes[v] for v in inc.loc[ctx_idx, c].values], dtype=np.float64))
        cq.append(np.array([codes.get(v, np.nan) for v in inc.loc[qry_idx, c].values], dtype=np.float64))
    return np.column_stack([Xc] + cc), np.column_stack([Xq] + cq)


def score(pr):
    """Summarize incident predictions on the current evaluation fold."""
    acc_org = pd.Series(pr == yE).groupby(oE).mean().mean()
    return {
        "macro_f1": round(100 * f1_score(yE, pr, average="macro"), 3),
        "f1_BP_FP_TP": (100 * f1_score(yE, pr, average=None, labels=[0, 1, 2])).round(2).tolist(),
        "acc": round(100 * accuracy_score(yE, pr), 3),
        "acc_per_org_mean": round(100 * acc_org, 3),
    }


pos_E = pd.Series(np.arange(len(E)), index=E)
E_by_org = pd.Series(E).groupby(oE).apply(list)
res = {
    "partition": args.partition,
    "seed": s,
    "n_new_orgs": len(new),
    "n_E": int(len(E)),
    "tabpfn_version": getattr(tabpfn, "__version__", "unknown"),
    "torch": torch.__version__,
    "weights": os.path.basename(WEIGHTS),
    "T": {},
    "single_grade_orgs": {},
    "constant_feature_orgs": {},
    "TabPFN": {},
}
SAVE = {"E": np.array(E), "y": yE, "org": oE}
for k in KS:
    ts = time.time()
    sup = H[rank_H.values < k]
    sup_by_org = pd.Series(sup).groupby(inc.loc[sup, "OrgId"].values).apply(list)
    P = np.zeros((len(E), 3), dtype=np.float32)
    single = const = 0
    for o, qry in E_by_org.items():
        ctx = sup_by_org[o]
        yc = inc.loc[ctx, "y"].values
        rows = pos_E.loc[qry].values
        # A single observed class defines the prediction without fitting a classifier.
        if len(np.unique(yc)) == 1:
            P[rows, yc[0]] = 1.0
            single += 1
            continue
        Xc, Xq = design(ctx, qry)
        try:
            clf.fit(Xc, yc)
            pq = clf.predict_proba(Xq)
        except TabPFNValidationError as e:
            if "All features are constant" not in str(e):
                raise
            P[rows, int(np.bincount(yc, minlength=3).argmax())] = 1.0
            const += 1
            continue
        P[rows[:, None], np.asarray(clf.classes_)[None, :]] = pq
    res["TabPFN"][k] = score(P.argmax(1))
    res["single_grade_orgs"][k] = single
    res["constant_feature_orgs"][k] = const
    res["T"][k] = round(time.time() - ts, 1)
    SAVE[f"P_k{k}"] = P
    log("k", k, "done; single-grade orgs", single, "constant-feature orgs", const)
res["total_s"] = round(time.time() - t0, 1)
res["gpu_max_mem_mib"] = int(torch.cuda.max_memory_allocated() // 2**20)
np.savez_compressed(f"{OUT}/tabpfn_{tag}.npz", **SAVE)
with open(f"{OUT}/tabpfn_{tag}.json", "w") as f:
    json.dump(res, f, indent=1)
log("done")
