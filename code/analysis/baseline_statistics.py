"""Compute descriptive and paired statistics for the initial evaluation and development ablations."""

import json
import statistics as st
from pathlib import Path

C = Path(__file__).resolve().parents[2] / "results" / "first_test"
CS = Path(__file__).resolve().parents[2] / "results" / "development"
L = lambda p: json.load(open(p))
ms = lambda v: [round(st.mean(v), 2), round(st.stdev(v), 2)]
out = {}
ctrl = [L(f"{C}/pilot_controls_lock_s{s}.json") for s in range(5)]
prot = [L(f"{C}/pilot_proto_lock_s{s}.json") for s in range(5)]
KS = ["0", "5", "10", "20", "50"]
tab = {}
for key in ["P", "C6", "C2", "C3", "C5", "C1", "C4"]:
    src = prot if key in ("P", "C6") else ctrl
    tab[key] = {k: ms([x[key][k]["macro_f1"] for x in src]) for k in KS}
tab["hist"] = ms([x["hist"]["macro_f1"] for x in ctrl])
out["locked_macro_f1_mean_sd"] = tab
out["locked_paired_EpiTA_minus_refit"] = {
    k: [round(p["P"][k]["macro_f1"] - c["C1"][k]["macro_f1"], 2) for p, c in zip(prot, ctrl)] for k in KS[1:]
}
out["locked_paired_EpiTA_minus_SM"] = {
    k: [round(p["P"][k]["macro_f1"] - p["C6"][k]["macro_f1"], 2) for p in prot] for k in KS[1:]
}
out["locked_k10_perclass_f1_mean_sd"] = {
    key: [ms(c) for c in zip(*[x[key]["10"]["f1_BP_FP_TP"] for x in src])]
    for key, src in [
        ("P", prot),
        ("C6", prot),
        ("C2", ctrl),
        ("C3", ctrl),
        ("C5", ctrl),
        ("C1", ctrl),
        ("C4", ctrl),
    ]
}
out["locked_k10_acc_pooled_and_per_org"] = {
    key: [ms([x[key]["10"]["acc"] for x in src]), ms([x[key]["10"]["acc_per_org_mean"] for x in src])]
    for key, src in [("P", prot), ("C6", prot)]
}
runs = [(p, s) for p in "AB" for s in range(3)]
full = {r: L(f"{CS}/proto_{r[0]}_s{r[1]}.json") for r in runs}
cdev = {r: L(f"{CS}/controls_{r[0]}_s{r[1]}.json") for r in runs}
dev = {
    "EpiTA": {k: ms([full[r]["P"][k]["macro_f1"] for r in runs]) for k in KS[1:]},
    "SM": {k: ms([full[r]["C6"][k]["macro_f1"] for r in runs]) for k in KS[1:]},
    "base_alone": ms([full[r]["base"]["macro_f1"] for r in runs]),
}
for c in ["C1", "C2", "C3", "C4", "C5"]:
    dev[c] = {k: ms([cdev[r][c][k]["macro_f1"] for r in runs]) for k in KS[1:]}
for v in ["no_levels", "no_base", "no_nbr", "k10_only"]:
    ab = {r: L(f"{CS}/ablation_{v}_{r[0]}_s{r[1]}.json") for r in runs}
    dev[v] = {k: ms([ab[r]["P"][k]["macro_f1"] for r in runs]) for k in KS[1:]}
    dev[v + "_paired_delta"] = {
        k: ms([ab[r]["P"][k]["macro_f1"] - full[r]["P"][k]["macro_f1"] for r in runs]) for k in KS[1:]
    }
    dev[v + "_n_runs_above_full"] = {
        k: sum(ab[r]["P"][k]["macro_f1"] > full[r]["P"][k]["macro_f1"] for r in runs) for k in KS[1:]
    }
    if v == "no_base":
        dev["stacker_over_counts_minus_SM_per_run"] = {
            k: [round(ab[r]["P"][k]["macro_f1"] - full[r]["C6"][k]["macro_f1"], 2) for r in runs]
            for k in KS[1:]
        }
ov = {r: L(f"{CS}/check_orgval_{r[0]}_s{r[1]}.json") for r in runs}
dev["orgval"] = {k: ms([ov[r]["P"][k]["macro_f1"] for r in runs]) for k in KS[1:]}
dev["orgval_paired_delta_per_run"] = {
    k: [round(ov[r]["P"][k]["macro_f1"] - full[r]["P"][k]["macro_f1"], 2) for r in runs] for k in KS[1:]
}
dev["EpiTA_minus_SM_per_run"] = {
    k: [round(full[r]["P"][k]["macro_f1"] - full[r]["C6"][k]["macro_f1"], 2) for r in runs] for k in KS[1:]
}
dev["orgval_minus_SM_per_run"] = {
    k: [round(ov[r]["P"][k]["macro_f1"] - ov[r]["C6"][k]["macro_f1"], 2) for r in runs] for k in KS[1:]
}
dev["EpiTA_minus_refit_per_run"] = {
    k: [round(full[r]["P"][k]["macro_f1"] - cdev[r]["C1"][k]["macro_f1"], 2) for r in runs] for k in KS[1:]
}
dev["runs"] = [f"{p}_s{s}" for p, s in runs]
out["dev"] = dev
print(json.dumps(out, indent=1))
