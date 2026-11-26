"""Verify the original organization assignments and export the three disjoint groups."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

C = Path(__file__).resolve().parents[2]
split = json.load(open(f"{C}/data/org_split.json"))
inc = pd.read_parquet(f"{C}/data/incidents.parquet", columns=["OrgId"])
size = inc["OrgId"].value_counts()
elig = np.sort(size[size >= 50].index.values)
seen = set()
for s in [0, 1, 2]:
    perm = np.random.default_rng([s, s]).permutation(elig)
    seen |= {int(o) for o in perm[s::5]}
never = sorted(set(int(o) for o in elig) - seen)
perm = np.random.default_rng(20261019).permutation(never)
lock = sorted(int(o) for o in perm[: len(never) // 2])
dev_random = sorted(int(o) for o in perm[len(never) // 2 :])
dev_step1 = sorted(seen)
assert len(elig) == split["eligible"] == 1237
assert len(dev_step1) == split["evaluated_in_step1"] == 611
assert len(never) == split["never_evaluated"] == 626
assert lock == sorted(split["lock"]), "locked group differs"
assert sorted(dev_step1 + dev_random) == sorted(split["dev"]), "development group differs"
assert (
    not (set(lock) & set(dev_step1))
    and not (set(lock) & set(dev_random))
    and not (set(dev_step1) & set(dev_random))
)
os.makedirs(f"{C}/work", exist_ok=True)
rows = (
    [(o, "development_step1") for o in dev_step1]
    + [(o, "development_random") for o in dev_random]
    + [(o, "locked") for o in lock]
)
df = pd.DataFrame(rows, columns=["OrgId", "group"]).sort_values("OrgId")
df["graded_incidents"] = df["OrgId"].map(size).astype(int)
df.to_csv(f"{C}/work/org_groups.csv", index=False)
print(df["group"].value_counts().to_dict(), "checks passed; written", f"{C}/work/org_groups.csv")
