"""Plot the revised evaluation from the aggregated metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}
)
HERE = Path(__file__).resolve().parent
D = json.load(open(HERE.parents[1] / "results" / "revision_numbers.json"))
F = HERE.parents[1] / "work" / "figures"
F.mkdir(parents=True, exist_ok=True)
L = D["lock"]
KS = ["5", "10", "20", "50"]
NAMES = {
    "P": "EpiTA (ours)",
    "C6": "Support matching",
    "C2": "Prior correction",
    "C5": "Neighbor prior",
    "C3": "Tenant majority",
    "C1": "GBDT refit",
    "C4": "CatBoost",
}
COL = {
    "P": "#c0392b",
    "C6": "#2c7fb8",
    "C2": "#41ab5d",
    "C5": "#8c6bb1",
    "C3": "#fe9929",
    "C1": "#636363",
    "C4": "#bdbdbd",
}


def fig_budget():
    """Plot macro-F1 against the number of labeled onboarding incidents."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    xs = [int(k) for k in KS]
    m = [L["EpiTA_rev_ms"][k][0] for k in KS]
    sd = [L["EpiTA_rev_ms"][k][1] for k in KS]
    ax.errorbar(xs, m, yerr=sd, marker="o", ms=3.5, lw=1.8, color=COL["P"], capsize=2, label=NAMES["P"])
    ax.plot(
        xs,
        [L["EpiTA_first_ms"][k][0] for k in KS],
        marker="o",
        ms=2.5,
        lw=0.9,
        ls="--",
        color=COL["P"],
        alpha=0.7,
        label="EpiTA, first test",
    )
    ax.plot(xs, [L["SM"][k] for k in KS], marker="o", ms=3.5, lw=1.1, color=COL["C6"], label=NAMES["C6"])
    for a in ["C2", "C5", "C3", "C1", "C4"]:
        ax.plot(
            xs,
            [L["controls_ms"][a][k][0] for k in KS],
            marker="o",
            ms=3.5,
            lw=1.1,
            color=COL[a],
            label=NAMES[a],
        )
    h = L["controls_ms"]["hist"][0]
    ax.axhline(h, ls="--", lw=1, color="black")
    ax.text(50, h + 0.6, "Full history", ha="right", va="bottom", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Labeled incidents per new organization, $k$")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(45, 96)
    ax.grid(alpha=0.3, lw=0.5)
    hs, ls = ax.get_legend_handles_labels()
    order = [ls.index(NAMES["P"])] + [i for i in range(len(ls)) if ls[i] != NAMES["P"]]
    ax.legend([hs[i] for i in order], [ls[i] for i in order], fontsize=6.8, loc="lower right", ncol=2)
    fig.savefig(F / "fig_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_confusion():
    """Plot class-conditional prediction frequencies at ten labels."""
    PR = L["k10_precision_recall"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    for ax, a, title in zip(
        axes, ["EpiTA_rev", "SM", "hist"], ["EpiTA", "Support matching", "Full history, reference"]
    ):
        rn = np.array(PR[a]["conf_rownorm_mean"])
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{rn[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if rn[i, j] > 55 else "black",
                )
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(["BP", "FP", "TP"])
        ax.set_yticklabels(["BP", "FP", "TP"])
        ax.set_xlabel("Recommended grade")
        ax.set_title(title, fontsize=8.5)
    axes[0].set_ylabel("Analyst grade")
    fig.tight_layout()
    fig.savefig(F / "fig_confusion.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_tenants():
    """Plot the empirical distribution of accuracy across organizations."""
    A = L["acc_per_org_arrays"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for a, key in [("P", "EpiTA_rev"), ("C6", "SM"), ("C2", "C2"), ("C1", "C1")]:
        v = np.sort(np.array(A[key]))
        ax.plot(
            v, np.arange(1, len(v) + 1) / len(v), color=COL[a], lw=1.8 if a == "P" else 1.1, label=NAMES[a]
        )
    ax.set_xlabel("Accuracy per organization at $k=10$, mean of five seeds")
    ax.set_ylabel("Fraction of organizations")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(F / "fig_tenants.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_coverage():
    """Plot accuracy by matching level and by title coverage across organizations."""
    lv = L["levels"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    groups = ["title", "detector", "category", "none"]
    labels = ["Title", "Detector\nonly", "Category\nonly", "None"]
    x = np.arange(len(groups))
    a1.bar(x - 0.19, [lv[g]["acc_SM"] for g in groups], 0.36, color=COL["C6"], label="Support matching")
    v = np.array([lv[g]["acc_EpiTA_per_seed"] for g in groups])
    m = v.mean(1)
    a1.bar(
        x + 0.19,
        m,
        0.36,
        color=COL["P"],
        label="EpiTA",
        yerr=np.vstack([m - v.min(1), v.max(1) - m]),
        capsize=2,
        error_kw={"lw": 0.8},
    )
    a1.set_xticks(x)
    a1.set_xticklabels([f"{l}\n{100 * lv[g]['share']:.1f}%" for l, g in zip(labels, groups)], fontsize=7.5)
    a1.set_ylim(50, 100)
    a1.set_ylabel("Accuracy (%)")
    a1.set_title("(a) Most specific level with a match", fontsize=8.5)
    a1.legend(fontsize=7, loc="upper right")
    a1.grid(axis="y", alpha=0.3, lw=0.5)
    po = L["per_org"]["arrays"]
    cov = 100 * np.array(po["title_cov"])
    gain = 100 * (np.array(po["acc_EpiTA"]) - np.array(po["acc_SM"]))
    a2.scatter(cov, gain, s=6, color="#9e9e9e", alpha=0.7, lw=0)
    qs = np.quantile(cov, [0, 0.2, 0.4, 0.6, 0.8, 1])
    b = np.clip(np.searchsorted(qs, cov, side="right") - 1, 0, 4)
    xm = [cov[b == j].mean() for j in range(5)]
    ym = [gain[b == j].mean() for j in range(5)]
    a2.plot(xm, ym, marker="o", ms=4, color=COL["P"], lw=1.4, label="Mean within quintiles")
    a2.axhline(0, color="black", lw=0.7)
    med = 100 * L["coverage_gain"]["median_title_coverage"]
    a2.axvline(med, color="black", lw=0.8, ls="--")
    a2.text(med + 1.5, a2.get_ylim()[1] * 0.92, f"median {med:.0f}%", fontsize=7, va="top")
    a2.set_xlabel("Evaluation incidents whose title is in the support set (%)", fontsize=7.5)
    a2.set_ylabel("EpiTA minus support matching,\naccuracy per organization (points)", fontsize=7.5)
    a2.set_title("(b) Organizations", fontsize=8.5)
    a2.legend(fontsize=7, loc="lower left")
    a2.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(F / "fig_coverage.pdf", bbox_inches="tight")
    plt.close(fig)
    return xm, ym


def fig_operating():
    """Plot true-positive precision and macro-F1 across the weight grid."""
    cur = L["tradeoff_curve"]
    rec = np.array([c["tp_recall"] for c in cur])
    mf = np.array([c["macro_f1"] for c in cur])
    prec = np.array([c["tp_precision"] for c in cur])
    w = np.array([c["w"] for c in cur])
    op = L["operating_point"]
    sm_rec, sm_prec = op["SM_precision_recall"]["recall"][2][0], op["SM_precision_recall"]["precision"][2][0]
    sm_mf = L["SM"]["10"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    fx = L["operating_point_fixed_target"]
    for ax, yv, yl, smy in [
        (a1, mf, "Macro-F1 (%)", sm_mf),
        (a2, prec, "Precision for true positives (%)", sm_prec),
    ]:
        ax.plot(rec, yv, color=COL["P"], lw=1.6, label="EpiTA, weight $w$ on TP, $1 \\leq w \\leq 5$")
        i1 = int(np.argmin(np.abs(w - 1.0)))
        ax.plot(rec[i1], yv[i1], "o", color=COL["P"], ms=5, label="$w=1$, registered rule")
        yf = fx["macro_f1_ms"][0] if ax is a1 else fx["precision_ms"][2][0]
        ax.plot(
            fx["recall_ms"][2][0],
            yf,
            "s",
            color="black",
            ms=5,
            mfc="white",
            label=f"$w={fx['w']:.2f}$, chosen on development for 80.3% recall",
        )
        ax.plot(sm_rec, smy, "D", color=COL["C6"], ms=5, label="Support matching")
        ax.axvline(sm_rec, color=COL["C6"], lw=0.7, ls=":")
        ax.set_xlabel("Recall for true positives (%)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3, lw=0.5)
    a1.set_title("(a) Macro-F1", fontsize=8.5)
    a2.set_title("(b) Precision for true positives", fontsize=8.5)
    a1.set_ylim(79.5, 85.5)
    a2.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "fig_operating.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_budget()
    fig_confusion()
    fig_tenants()
    xm, ym = fig_coverage()
    print("coverage quintile means:", [round(v, 1) for v in xm], [round(v, 2) for v in ym])
    fig_operating()
    print("figures written to", F)
