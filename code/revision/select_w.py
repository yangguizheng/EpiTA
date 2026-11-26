"""Choose the smallest true-positive weight meeting the pooled development baseline recall at ten labels."""

import json
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parents[2]
runs = [(p, s) for p in "AB" for s in range(3)]
P, SM, Y = [], [], []
per_run = {}
for p, s in runs:
    z = np.load(f"{C}/work/results/revision/epita_dev{p}_full_s{s}.npz")
    P.append(z["P_k10"]), SM.append(z["C6_k10"]), Y.append(z["y"])
    tp = z["y"] == 2
    per_run[f"{p}_s{s}"] = {
        "SM_tp_recall": round(100 * float((z["C6_k10"][tp] == 2).mean()), 3),
        "EpiTA_tp_recall_w1": round(100 * float((z["P_k10"].argmax(1)[tp] == 2).mean()), 3),
    }
P, SM, Y = np.concatenate(P), np.concatenate(SM), np.concatenate(Y)
tp = Y == 2
target = float((SM[tp] == 2).mean())
grid = np.round(np.arange(1.0, 5.0001, 0.01), 2)
rec = []
for w in grid:
    pr = (P * np.array([1.0, 1.0, w])).argmax(1)
    rec.append(float((pr[tp] == 2).mean()))
rec = np.array(rec)
ok = np.where(rec >= target)[0]
w_star = float(grid[ok[0]]) if len(ok) else None
out = {
    "rule": "smallest w in 1.00..5.00 (step 0.01) with pooled dev TP recall of EpiTA >= that of support matching, k=10",
    "w_star": w_star,
    "dev_SM_tp_recall": round(100 * target, 3),
    "dev_EpiTA_tp_recall_at_w1": round(100 * rec[0], 3),
    "dev_EpiTA_tp_recall_at_w_star": round(100 * rec[ok[0]], 3) if len(ok) else None,
    "n_dev_rows_pooled": int(len(Y)),
    "per_run": per_run,
}
with open(f"{C}/work/results/revision/operating_point.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
