"""Run one stage of the EpiTA evaluation using the active Python environment."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *arguments):
    """Run a repository script, stopping immediately if an experiment fails."""
    subprocess.run([sys.executable, str(ROOT / "code" / script), *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "development", "initial", "adapt", "tabpfn", "locked"])
    stage = parser.parse_args().stage
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if stage == "tabpfn":
        os.environ["OMP_NUM_THREADS"] = "4"
    if stage == "prepare":
        run("features/guide_explore.py")
        run("features/guide_features.py")
        run("features/make_org_split.py")
        run("revision/recover_split.py")
    elif stage == "initial":
        for seed in range(5):
            run("first_test/pilot_controls.py", "--newset", "lock", "--seed", seed)
            run("first_test/pilot_proto.py", "--newset", "lock", "--seed", seed)
        run("first_test/pilot_summary.py", "lock", "0,1,2,3,4")
    elif stage == "locked":
        for seed in range(5):
            run("revision/epita.py", "--newset", "lock", "--seed", seed)
    else:
        for partition in ("A", "B"):
            for seed in range(3):
                fold = ("--partition", partition, "--seed", seed)
                if stage == "development":
                    run("first_test/tenant_controls.py", *fold)
                    run("first_test/tenant_proto.py", *fold)
                    for variant in ("no_levels", "no_base", "no_nbr", "k10_only"):
                        run("first_test/ablation.py", *fold, "--variant", variant)
                    run("first_test/check_orgval.py", *fold, "--variant", "orgval")
                elif stage == "tabpfn":
                    run("revision/tabpfn_dev.py", *fold)
                else:
                    for variant in ("full", "no_levels", "no_base", "no_nbr", "k10_only", "counts_only"):
                        run("revision/epita.py", "--newset", "dev", *fold, "--variant", variant)
        if stage == "adapt":
            run("revision/select_w.py")


if __name__ == "__main__":
    main()
