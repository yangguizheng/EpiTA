"""Convert the GUIDE training CSV to Parquet and summarize incident and organization coverage."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

C = Path(__file__).resolve().parents[2]
t0 = time.time()
df = pd.read_csv(f"{C}/data/GUIDE_Train.csv", engine="pyarrow")
print("loaded", df.shape, f"{time.time() - t0:.0f}s", flush=True)
df.to_parquet(f"{C}/data/train.parquet")
out = {"rows": int(len(df)), "columns": list(df.columns)}
out["grade_rows"] = df["IncidentGrade"].value_counts(dropna=False).to_dict()
key = ["OrgId", "IncidentId"]
inc = df.groupby(key, sort=False)
out["n_orgs"] = int(df["OrgId"].nunique())
out["n_incidents"] = int(inc.ngroups)
out["incident_id_unique_globally"] = bool(df["IncidentId"].nunique() == inc.ngroups)
out["n_alerts"] = int(df["AlertId"].nunique())
out["n_detectors"] = int(df["DetectorId"].nunique())
out["n_alert_titles"] = int(df["AlertTitle"].nunique())
out["categories"] = df["Category"].value_counts().to_dict()
g = inc["IncidentGrade"].agg(lambda s: s.dropna().nunique())
out["incidents_with_mixed_grade"] = int((g > 1).sum())
out["incidents_without_grade"] = int((g == 0).sum())
ig = inc["IncidentGrade"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
out["grade_incidents"] = ig.value_counts(dropna=False).to_dict()
na = inc["AlertId"].nunique()
out["alerts_per_incident_q"] = np.quantile(na, [0.5, 0.9, 0.99, 1]).tolist()
out["share_single_alert_incidents"] = float((na == 1).mean())
nd = inc["DetectorId"].nunique()
out["share_single_detector_incidents"] = float((nd == 1).mean())
per_org = df.groupby("OrgId")["IncidentId"].nunique()
out["incidents_per_org_q"] = np.quantile(per_org, [0.1, 0.5, 0.9, 0.99, 1]).tolist()
out["orgs_ge_50_incidents"] = int((per_org >= 50).sum())
out["share_incidents_in_orgs_ge_50"] = float(per_org[per_org >= 50].sum() / per_org.sum())
det_orgs = df.groupby("DetectorId")["OrgId"].nunique()
out["detectors_in_one_org"] = int((det_orgs == 1).sum())
det_inc = df.groupby("DetectorId")["IncidentId"].nunique()
out["incidents_per_detector_q"] = np.quantile(det_inc, [0.5, 0.9, 0.99, 1]).tolist()
top = det_inc.sort_values(ascending=False)
out["share_incidents_top10_detectors"] = float(top.iloc[:10].sum() / top.sum())
ts = pd.to_datetime(df["Timestamp"])
out["time_range"] = [str(ts.min()), str(ts.max())]
out["mitre_missing_share"] = float(df["MitreTechniques"].isna().mean())
out["entity_types"] = df["EntityType"].value_counts().to_dict()

gi = ig.dropna().reset_index()
gi.columns = ["OrgId", "IncidentId", "grade"]
maj = gi.groupby("OrgId")["grade"].agg(lambda s: s.value_counts().index[0])
out["org_majority_acc_in_sample"] = float((gi["grade"] == gi["OrgId"].map(maj)).mean())
out["global_majority_acc"] = float((gi["grade"] == gi["grade"].value_counts().index[0]).mean())

mix = gi.groupby("OrgId")["grade"].value_counts(normalize=True).unstack(fill_value=0)
big = gi.groupby("OrgId").size()
mix = mix[big.reindex(mix.index) >= 50]
out["org_grade_mix_q10_50_90"] = {
    c: np.quantile(mix[c], [0.1, 0.5, 0.9]).round(3).tolist() for c in mix.columns
}
with open(f"{C}/data/explore.json", "w") as f:
    json.dump(out, f, indent=1, default=str)
for k, v in out.items():
    if k not in ("columns", "entity_types", "categories"):
        print(k, v)
print("done", f"{time.time() - t0:.0f}s")
