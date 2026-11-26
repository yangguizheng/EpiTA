"""Measure evaluation accuracy by the most specific support match at ten labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

(Path(__file__).resolve().parents[2] / "work" / "analysis").mkdir(parents=True, exist_ok=True)
N = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[2] / "work" / "analysis" / "coverage_numbers.json"
K = 10
LEVELS = ["title", "det", "cat"]

inc = pd.read_parquet(N / "data/incidents.parquet").reset_index(drop=True)
lock = set(json.load(open(N / "data/org_split.json"))["lock"])
d = inc[inc.OrgId.isin(lock)].sort_values("ts_first", kind="stable")
rank = d.groupby("OrgId").cumcount()
half = d.OrgId.map(d.OrgId.value_counts()) // 2
first = rank.values < half.values
H, rH = d[first], rank[first]
S = H[rH.values < K]
seen = {lvl: S.groupby("OrgId")[lvl].apply(set).to_dict() for lvl in LEVELS}

preds = [np.load(N / f"results/first_test/pilot_pred_proto_lock_s{s}.npz") for s in range(5)]
E, y, org = preds[0]["E"], preds[0]["y"], preds[0]["org"]
assert set(E.tolist()) == set(d.index[~first].tolist())
for z in preds[1:]:
    assert np.array_equal(z["E"], E) and np.array_equal(z["y"], y)
Ed = inc.loc[E]
assert np.array_equal(Ed["OrgId"].values, org)
match = {lvl: np.array([v in seen[lvl].get(o, set()) for o, v in zip(org, Ed[lvl].values)]) for lvl in LEVELS}
level = np.where(match["title"], 0, np.where(match["det"], 1, np.where(match["cat"], 2, 3)))
names = ["title", "detector", "category", "none"]

ok = {a: np.array([z[a] == y for z in preds]) for a in ["P", "C6"]}
out = {"k": K, "n_eval": int(len(E)), "n_orgs": int(len(np.unique(org)))}


mt = match["title"]
out["reproduce_v3"] = {
    "share_title_matched": float(mt.mean()),
    "acc_title_matched": {a: (100 * ok[a][:, mt].mean(1)).round(2).tolist() for a in ok},
    "acc_title_unmatched": {a: (100 * ok[a][:, ~mt].mean(1)).round(2).tolist() for a in ok},
}


out["levels"] = {}
for j, nm in enumerate(names):
    m = level == j
    out["levels"][nm] = {
        "share": float(m.mean()),
        "n": int(m.sum()),
        **{f"acc_{a}": (100 * ok[a][:, m].mean(1)).round(3).tolist() for a in ok},
    }


orgs, inv = np.unique(org, return_inverse=True)
n = np.bincount(inv)
cov = np.bincount(inv, weights=mt.astype(float)) / n
acc = {a: np.mean([np.bincount(inv, weights=ok[a][s].astype(float)) / n for s in range(5)], 0) for a in ok}
gain = 100 * (acc["P"] - acc["C6"])
med = float(np.median(cov))
q = cov < med
out["reproduce_v3"].update(
    {
        "median_title_coverage": med,
        "gain_below_median": float(gain[q].mean()),
        "gain_above_median": float(gain[~q].mean()),
        "n_below": int(q.sum()),
    }
)
out["per_org"] = {
    "org": orgs.tolist(),
    "title_coverage": cov.tolist(),
    "acc_P": acc["P"].tolist(),
    "acc_C6": acc["C6"].tolist(),
    "gain_points": gain.tolist(),
}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_org"}, indent=1))
