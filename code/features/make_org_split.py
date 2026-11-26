"""Recreate the seeded development and locked organization split from incident counts."""

import hashlib
import json
import os

import guide_gap_lib as L
import numpy as np

OUT = f"{L.C}/data"
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f"{OUT}/org_split.json"), "split already fixed"
seen = set()
for s in [0, 1, 2]:
    S = L.setup("org", s, s)
    seen |= {int(o) for o in S["held"]}
inc = S["inc"]
size = inc["OrgId"].value_counts()
elig = sorted(int(o) for o in size[size >= 50].index)
never = sorted(set(elig) - seen)
perm = np.random.default_rng(20261019).permutation(never)
lock = sorted(int(o) for o in perm[: len(never) // 2])
dev = sorted(set(elig) - set(lock))
n_inc = lambda orgs: int(inc["OrgId"].isin(orgs).sum())
out = {
    "eligible": len(elig),
    "evaluated_in_step1": len(seen),
    "never_evaluated": len(never),
    "lock": lock,
    "dev": dev,
    "n_lock": len(lock),
    "n_dev": len(dev),
    "incidents_lock": n_inc(lock),
    "incidents_dev": n_inc(dev),
    "incidents_small_orgs": int(len(inc) - n_inc(elig)),
}
blob = json.dumps(out, indent=1)
with open(f"{OUT}/org_split.json", "w") as f:
    f.write(blob)
print(
    {k: v for k, v in out.items() if k not in ("lock", "dev")}, "md5", hashlib.md5(blob.encode()).hexdigest()
)
