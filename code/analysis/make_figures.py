"""Plot the experiment design, support coverage and results of the initial evaluation."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}
)
R = Path(__file__).resolve().parents[2] / "results"
F = Path(__file__).resolve().parents[2] / "work" / "figures"
F.mkdir(parents=True, exist_ok=True)
SEEDS = range(5)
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


def load_lock():
    """Collect the five locked-run metric dictionaries for each method."""
    arms = {}
    for s in SEEDS:
        c = json.load(open(R / "first_test" / f"pilot_controls_lock_s{s}.json"))
        p = json.load(open(R / "first_test" / f"pilot_proto_lock_s{s}.json"))
        for a in ["C1", "C2", "C3", "C4", "C5"]:
            arms.setdefault(a, []).append(c[a])
        for a in ["P", "C6"]:
            arms.setdefault(a, []).append(p[a])
        arms.setdefault("hist", []).append(c["hist"])
    return arms


def fig_overview():
    """Draw the episode-training and onboarding stages of the adapter."""
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37)
    ax.axis("off")
    W, H = 21.5, 11

    def box(x, y, text, fc):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), W, H, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec="#444444", lw=0.8
            )
        )
        ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=6.9, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#444444")
        )

    xs, top, bot = [0.5, 26, 51.5, 77], 24, 3
    box(xs[0], top, "Training tenants\nwith full triage history", "#f0f0f0")
    box(xs[1], top, "Tenant-agnostic\nbase model\ncross-fitted over tenants", "#deebf7")
    box(xs[2], top, "Onboarding episodes\nsupport: first $k$ incidents\nquery: later incidents", "#deebf7")
    box(xs[3], top, "Stacker trained on\nepisode features\n$k \\in \\{5, 10, 20, 50\\}$", "#fff7bc")
    box(xs[0], bot, "New tenant\nfirst $k$ labeled incidents\nunlabeled alert profile", "#fde0dd")
    box(
        xs[1],
        bot,
        "Episode features\nbase probabilities\nsupport counts per level\nneighbor-tenant label mix",
        "#e5f5e0",
    )
    box(xs[2], bot, "Trained stacker", "#fff7bc")
    box(xs[3], bot, "TP, BP or FP for the\ntenant's later incidents", "#ffffff")
    for i in range(3):
        arrow(xs[i] + W + 0.6, top + H / 2, xs[i + 1] - 0.6, top + H / 2)
        arrow(xs[i] + W + 0.6, bot + H / 2, xs[i + 1] - 0.6, bot + H / 2)
    arrow(xs[1] + W / 2, top - 0.5, xs[1] + W / 2, bot + H + 0.5)
    arrow(xs[3] + W / 2 - 3, top - 0.5, xs[2] + W / 2 + 3, bot + H + 0.5)
    fig.savefig(F / "fig_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_heterogeneity():
    """Plot the class distribution of each development organization."""
    import csv

    rows = list(csv.DictReader(open(R / "development" / "dev_tenant_grade_mix.csv")))
    bp = np.array([float(r["BenignPositive"]) for r in rows])
    fp = np.array([float(r["FalsePositive"]) for r in rows])
    tp = np.array([float(r["TruePositive"]) for r in rows])
    order = np.lexsort((fp, bp))[::-1]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.stackplot(
        x,
        bp[order],
        fp[order],
        tp[order],
        colors=["#9ecae1", "#fdae6b", "#e34a33"],
        labels=["Benign positive", "False positive", "True positive"],
        linewidth=0,
    )
    ax.set_xlim(0, len(order) - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Development tenants, sorted by share of benign positives ({len(order)} tenants)")
    ax.set_ylabel("Share of graded incidents")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.5, frameon=False)
    fig.savefig(F / "fig_heterogeneity.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_budget(arms):
    """Plot macro-F1 against the number of labeled onboarding incidents."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    xs = [int(k) for k in KS]
    for a in ["P", "C6", "C2", "C5", "C3", "C1", "C4"]:
        m = [np.mean([r[k]["macro_f1"] for r in arms[a]]) for k in KS]
        ax.plot(xs, m, marker="o", ms=3.5, lw=1.8 if a == "P" else 1.1, color=COL[a], label=NAMES[a])
    h = np.mean([r["macro_f1"] for r in arms["hist"]])
    ax.axhline(h, ls="--", lw=1, color="black")
    ax.text(50, h + 0.6, "Full history", ha="right", va="bottom", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Labeled incidents per new tenant, $k$")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(45, 96)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.savefig(F / "fig_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_tenants():
    """Plot the empirical distribution of accuracy across organizations."""
    accs = {a: [] for a in ["P", "C6", "C2", "C1"]}
    for s in SEEDS:
        pp = np.load(R / "first_test" / f"pilot_pred_proto_lock_s{s}.npz")
        pc = np.load(R / "first_test" / f"pilot_pred_controls_lock_s{s}.npz")
        y, org = pp["y"], pp["org"]
        orgs, inv = np.unique(org, return_inverse=True)
        n = np.bincount(inv)
        for a in accs:
            pred = pp[a] if a in ("P", "C6") else pc[a]
            accs[a].append(np.bincount(inv, weights=(pred == y).astype(float)) / n)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for a in ["P", "C6", "C2", "C1"]:
        v = np.sort(np.mean(accs[a], axis=0))
        ax.plot(
            v, np.arange(1, len(v) + 1) / len(v), color=COL[a], lw=1.8 if a == "P" else 1.1, label=NAMES[a]
        )
    ax.set_xlabel("Per-tenant accuracy at $k=10$, mean of five seeds")
    ax.set_ylabel("Fraction of tenants")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(F / "fig_tenants.pdf", bbox_inches="tight")
    plt.close(fig)
    return {a: float(np.median(np.mean(accs[a], axis=0))) for a in accs}


def fig_protocol():
    """Schematic of the split of one organization's incidents, no data."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(-17, 101)
    ax.set_ylim(-1, 33)
    ax.axis("off")
    n, w = 40, 2.3

    def row(y, label, colors):
        ax.text(-1.5, y + 1.2, label, ha="right", va="center", fontsize=7.5)
        for j in range(n):
            ax.add_patch(plt.Rectangle((j * 2.5, y), w, 2.4, fc=colors[j], ec="#444444", lw=0.5))

    def brace(x0, x1, y, text, up=True):
        d = 1.0 if up else -1.0
        ax.plot([x0, x0, x1, x1], [y, y + d, y + d, y], color="#444444", lw=0.8)
        ax.text(
            (x0 + x1) / 2,
            y + 1.6 * d,
            text,
            ha="center",
            va="bottom" if up else "top",
            fontsize=7,
            linespacing=1.25,
        )

    sup, unl, ev, qry = "#c0392b", "#e0e0e0", "#ffffff", "#9ecae1"
    row(19, "New organization", [sup] * 4 + [unl] * 16 + [ev] * 20)
    brace(
        0,
        50 - 0.4,
        21.6,
        "onboarding period $H_o$:\nfirst $k$ incidents graded, support set $S_o^k$;\n"
        "profile $\\mathbf{u}_o$ on all incidents of $H_o$",
    )
    brace(
        50.2, 100 - 0.2, 21.6, "evaluation period $E_o$:\nrecommendations compared\nwith the analysts' grades"
    )
    ax.annotate(
        "",
        xy=(50 - 0.1, 18.4),
        xytext=(50 - 0.1, 15.8),
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8, mutation_scale=7),
    )
    ax.text(51, 16.4, "recommendations start", ha="left", va="center", fontsize=7)
    row(9, "Training organization", [sup] * 4 + [unl] * 16 + [qry] * 20)
    brace(
        0,
        50 - 0.4,
        8.4,
        "first half $H_o$: support set of its first\n$k$ incidents, $k \\in \\{5, 10, 20, 50\\}$;\n"
        "profile $\\mathbf{u}_o$ on all incidents of $H_o$",
        up=False,
    )
    brace(
        50.2,
        100 - 0.2,
        8.4,
        "second half $E_o$: query incidents;\ntheir grades are the targets\nof the stacker",
        up=False,
    )
    ax.text(
        50,
        32.8,
        "time order of the incidents of one organization $\\rightarrow$",
        ha="center",
        va="top",
        fontsize=7.5,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#444444", lw=0.5) for c in [sup, unl, ev, qry]]
    ax.legend(
        handles,
        [
            "graded, in the support set",
            "observed without grade",
            "graded by the method, evaluated",
            "query incident with known grade",
        ],
        loc="upper center",
        bbox_to_anchor=(0.56, 0.0),
        ncol=2,
        fontsize=7,
        frameon=False,
        handlelength=1.2,
        columnspacing=2.0,
    )
    fig.savefig(F / "fig_protocol.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_confusion():
    """Row-normalized confusion matrices at k = 10, mean over seeds, from tables_numbers.json."""
    d = json.load(open(Path(__file__).resolve().parents[2] / "work" / "analysis" / "tables_numbers.json"))[
        "k10_precision_recall"
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    for ax, a, title in zip(
        axes, ["P", "C6", "hist"], ["EpiTA", "Support matching", "Full history, reference"]
    ):
        cm = np.array(d[a]["confusion"])
        rn = 100 * cm / cm.sum(1, keepdims=True)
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


def fig_coverage():
    """Accuracy by the most specific matching level and gain per organization, from coverage_numbers.json."""
    d = json.load(open(Path(__file__).resolve().parents[2] / "work" / "analysis" / "coverage_numbers.json"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    groups = ["title", "detector", "category", "none"]
    labels = ["Title", "Detector\nonly", "Category\nonly", "None"]
    x = np.arange(len(groups))
    for off, a, name in [(-0.19, "C6", "Support matching"), (0.19, "P", "EpiTA")]:
        v = np.array([d["levels"][g][f"acc_{a}"] for g in groups])
        m = v.mean(1)
        err = None if a == "C6" else np.vstack([m - v.min(1), v.max(1) - m])
        a1.bar(x + off, m, 0.36, color=COL[a], label=name, yerr=err, capsize=2, error_kw={"lw": 0.8})
    a1.set_xticks(x)
    a1.set_xticklabels(
        [f"{l}\n{100 * d['levels'][g]['share']:.1f}%" for l, g in zip(labels, groups)], fontsize=7.5
    )
    a1.set_ylim(50, 100)
    a1.set_ylabel("Accuracy (%)")
    a1.set_title("(a) Most specific level with a match", fontsize=8.5)
    a1.legend(fontsize=7, loc="upper right")
    a1.grid(axis="y", alpha=0.3, lw=0.5)
    po = d["per_org"]
    cov = 100 * np.array(po["title_coverage"])
    gain = np.array(po["gain_points"])
    a2.scatter(cov, gain, s=6, color="#9e9e9e", alpha=0.7, lw=0)
    qs = np.quantile(cov, [0, 0.2, 0.4, 0.6, 0.8, 1])
    b = np.clip(np.searchsorted(qs, cov, side="right") - 1, 0, 4)
    xm = [cov[b == j].mean() for j in range(5)]
    ym = [gain[b == j].mean() for j in range(5)]
    a2.plot(xm, ym, marker="o", ms=4, color=COL["P"], lw=1.4, label="Mean within quintiles")
    a2.axhline(0, color="black", lw=0.7)
    med = 100 * d["reproduce_v3"]["median_title_coverage"]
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


def fig_growth():
    """Coverage of the evaluation incidents by support sets of growing size and agreement of their grades with the
    majority grade of the matching support incidents, from extra_numbers.json (make_extra_analyses.py)."""
    d = json.load(open(Path(__file__).resolve().parents[2] / "work" / "analysis" / "extra_numbers.json"))[
        "support_growth"
    ]
    ks = sorted(int(k) for k in d)
    groups = ["title", "detector", "category", "none"]
    labels = ["Title", "Detector only", "Category only", "None"]
    cols = ["#2c7fb8", "#7fcdbb", "#fdae6b", "#d9d9d9"]
    share = np.array([[100 * d[str(k)][g]["share"] for k in ks] for g in groups])
    agree = np.array([[100 * d[str(k)][g]["agree"] for k in ks] for g in groups])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a1.stackplot(ks, share, colors=cols, labels=labels, linewidth=0)
    a1.set_ylim(0, 100)
    a1.set_ylabel("Evaluation incidents (%)")
    a1.set_title("(a) Most specific level with a match", fontsize=8.5)
    a1.legend(fontsize=7, loc="upper left", framealpha=0.9)
    for g, c, lab in zip(range(4), ["#08519c", "#238b45", "#d94801", "#525252"], labels):
        a2.plot(ks, agree[g], marker="o", ms=3, lw=1.3, color=c, label=lab)
    a2.set_ylim(50, 100)
    a2.set_ylabel("Majority grade correct (%)")
    a2.set_title("(b) Agreement with the matching support incidents", fontsize=8.5)
    a2.legend(fontsize=7, loc="lower right", ncol=2)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlim(1, 50)
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        ax.axvline(10, color="black", lw=0.8, ls=":")
        ax.set_xlabel("Labeled incidents per new organization, $k$")
        ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(F / "fig_growth.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    which = set(sys.argv[1:]) or {
        "overview",
        "heterogeneity",
        "budget",
        "tenants",
        "protocol",
        "confusion",
        "coverage",
    }
    if "growth" in which:
        fig_growth()
    if "overview" in which:
        fig_overview()
    if "heterogeneity" in which:
        fig_heterogeneity()
    if "budget" in which:
        fig_budget(load_lock())
    if "tenants" in which:
        med = fig_tenants()
        print("median per-tenant accuracy at k=10:", {a: round(100 * v, 1) for a, v in med.items()})
    if "protocol" in which:
        fig_protocol()
    if "confusion" in which:
        fig_confusion()
    if "coverage" in which:
        xm, ym = fig_coverage()
        print("coverage quintile means:", [round(v, 1) for v in xm], [round(v, 2) for v in ym])
