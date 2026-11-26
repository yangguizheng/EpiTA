"""Aggregate evidence rows into incident features. Group by organization and incident to preserve identifier scope."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

C = Path(__file__).resolve().parents[2]
t0 = time.time()
df = pd.read_parquet(f"{C}/data/train.parquet")
df = df[df["IncidentGrade"].notna()].copy()
key = ["OrgId", "IncidentId"]
df["ts"] = pd.to_datetime(df["Timestamp"]).astype("int64") // 10**9
g = df.groupby(key, sort=False)
feat = pd.DataFrame(
    {
        "n_rows": g.size(),
        "n_alerts": g["AlertId"].nunique(),
        "n_detectors": g["DetectorId"].nunique(),
        "n_titles": g["AlertTitle"].nunique(),
        "ts_first": g["ts"].min(),
        "ts_span": g["ts"].max() - g["ts"].min(),
    }
)
feat["grade"] = g["IncidentGrade"].first()

cnt = df.groupby(key + ["DetectorId"], sort=False).size().rename("c").reset_index()
cnt = cnt.sort_values(key + ["c"], ascending=[True, True, False]).drop_duplicates(key)
first = df.drop_duplicates(key + ["DetectorId"])[key + ["DetectorId", "AlertTitle", "Category"]]
prim = cnt.merge(first, on=key + ["DetectorId"], how="left").set_index(key)
feat = feat.join(
    prim[["DetectorId", "AlertTitle", "Category"]].rename(
        columns={"DetectorId": "det", "AlertTitle": "title", "Category": "cat"}
    )
)
print("base", feat.shape, f"{time.time() - t0:.0f}s", flush=True)


def counts(col, prefix, top=None):
    """Count evidence values within each organization–incident pair."""
    s = df[col].fillna("NA").astype(str)
    if top:
        keep = s.value_counts().index[:top]
        s = s.where(s.isin(keep), "other")
    d = pd.crosstab([df["OrgId"], df["IncidentId"]], s)
    d.columns = [f"{prefix}_{c}" for c in d.columns]
    return d


for col, prefix in [
    ("EntityType", "ent"),
    ("EvidenceRole", "role"),
    ("Category", "catc"),
    ("SuspicionLevel", "susp"),
    ("LastVerdict", "verd"),
]:
    feat = feat.join(counts(col, prefix))
    print(col, feat.shape, f"{time.time() - t0:.0f}s", flush=True)
mt = df[["OrgId", "IncidentId", "MitreTechniques"]].dropna()
mt = mt.assign(t=mt["MitreTechniques"].str.split(";")).explode("t").reset_index(drop=True)
mt["t"] = mt["t"].str.strip()
top = mt["t"].value_counts().index[:40]
feat = feat.join(mt.groupby(key)["t"].nunique().rename("n_mitre"))
m2 = mt[mt["t"].isin(top)]
feat = feat.join(pd.crosstab([m2["OrgId"], m2["IncidentId"]], m2["t"]).add_prefix("mitre_"))
# Scrubbed identifier columns use their modal value as the missing-value sentinel.
ids = [
    "DeviceId",
    "Sha256",
    "IpAddress",
    "Url",
    "AccountSid",
    "AccountUpn",
    "AccountObjectId",
    "AccountName",
    "DeviceName",
    "NetworkMessageId",
    "EmailClusterId",
    "RegistryKey",
    "RegistryValueName",
    "RegistryValueData",
    "ApplicationId",
    "ApplicationName",
    "OAuthApplicationId",
    "FileName",
    "FolderPath",
    "ResourceIdName",
    "OSFamily",
    "OSVersion",
    "CountryCode",
    "State",
    "City",
]
setcols = {}
for c in ids:
    mode = df[c].mode(dropna=True).iloc[0]
    setcols[f"set_{c}"] = (df[c].notna() & (df[c] != mode)).astype(np.int32)
setdf = pd.DataFrame(setcols)
setdf[key] = df[key].values
feat = feat.join(setdf.groupby(key).sum())
for c in ["ThreatFamily", "Roles", "ResourceType", "AntispamDirection"]:
    feat = feat.join(df[df[c].notna()].groupby(key).size().rename(f"nn_{c}"))
feat = feat.fillna(0).reset_index()
for c in feat.columns:
    if feat[c].dtype == np.float64 and c not in ("ts_first", "ts_span"):
        feat[c] = feat[c].astype(np.float32)
feat.to_parquet(f"{C}/data/incidents.parquet")
print("saved", feat.shape, f"{time.time() - t0:.0f}s")
print(feat["grade"].value_counts().to_dict())
