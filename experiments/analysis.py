"""Aggregate the raw experiment CSVs into summary tables and report figures.

Usage (from the project root, after run_experiments):
    python -m experiments.analysis            # writes results/summary/*.csv, results/figures/*.png, results/summary.md

Reference value per instance: the exact solver's makespan. When B&B proved
optimality this is OPT and Cmax/ref is the true ratio; when it timed out it is
the best known makespan (<= every heuristic), so Cmax/ref is a LOWER estimate
of the true ratio and Cmax/LB an UPPER estimate. Both are reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

ALGO_COLORS = {"LS": "#257de0", "SPT": "#f47230", "LPT": "#00b894", "MULTIFIT": "#f2a600",
               "GA": "#ee7fac", "Hybrid GA": "#008a17", "B&B (exact)": "#6a4ce2"}
HEURISTICS = ["LS", "SPT", "LPT", "MULTIFIT"]
EPS = 1e-9


def _with_reference(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df["algorithm"] == "B&B (exact)"].set_index("instance_id")["makespan"].rename("ref")
    df = df.join(ref, on="instance_id")
    df["ratio"] = df["makespan"] / df["ref"]
    df["optimal_hit"] = (df["makespan"] - df["ref"]).abs() < EPS
    return df


def load(name: str, results_dir: Path = RESULTS) -> pd.DataFrame | None:
    path = results_dir / f"exp{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


# ----------------------------------------------------------------------------
# Experiment A
# ----------------------------------------------------------------------------
def summarize_A(a: pd.DataFrame) -> dict:
    a = _with_reference(a)
    inst = a[a["algorithm"] == "B&B (exact)"]
    h = a[a["algorithm"].isin(HEURISTICS)].copy()
    out = {}
    out["coverage"] = pd.DataFrame([{
        "instances": len(inst),
        "proven_optimal": int(inst["opt_proven"].sum()),
        "proven_share_%": 100 * inst["opt_proven"].mean(),
        "lpt_or_multifit_certified_by_LB_%": 100 * a[a["algorithm"].isin(["LPT", "MULTIFIT"])]
        .groupby("instance_id")["certified_optimal"].any().mean(),
    }])
    out["coverage_by_m_ratio"] = (inst.groupby(["m", "jobs_per_machine"])["opt_proven"].mean().mul(100)
                                  .rename("proven_%").reset_index())

    def agg(g):
        return pd.Series({
            "instances": len(g),
            "mean_ratio": g["ratio"].mean(),
            "median_ratio": g["ratio"].median(),
            "p95_ratio": g["ratio"].quantile(0.95),
            "max_ratio": g["ratio"].max(),
            "optimal_%": 100 * g["optimal_hit"].mean(),
            "mean_ratio_lb": g["ratio_lb"].mean(),
            "max_ratio_lb": g["ratio_lb"].max(),
            "mean_runtime_ms": 1000 * g["runtime_s"].mean(),
        })

    out["overall"] = h.groupby("algorithm").apply(agg, include_groups=False).reindex(HEURISTICS).reset_index()
    # proven-only (true ratios)
    hp = h[h["opt_proven"]]
    out["overall_proven_only"] = hp.groupby("algorithm").apply(agg, include_groups=False).reindex(HEURISTICS).reset_index()
    out["by_jobs_per_machine"] = h.groupby(["algorithm", "jobs_per_machine"]).apply(agg, include_groups=False).reset_index()
    out["by_distribution"] = h.groupby(["algorithm", "dist"]).apply(agg, include_groups=False).reset_index()
    out["by_m"] = h.groupby(["algorithm", "m"]).apply(agg, include_groups=False).reset_index()

    # worst observed (true ratio, proven instances only) vs the proven bound, per m
    w = hp.groupby(["algorithm", "m"]).agg(max_ratio=("ratio", "max"), bound=("bound", "first")).reset_index()
    w["share_of_bound_excess_%"] = 100 * (w["max_ratio"] - 1) / (w["bound"] - 1)
    out["worst_vs_bound"] = w

    # paired comparisons on the same instance
    piv = h.pivot_table(index="instance_id", columns="algorithm", values="makespan")
    rows = []
    for a1, a2 in (("LPT", "LS"), ("LPT", "SPT"), ("SPT", "LS"), ("MULTIFIT", "LPT")):
        d = piv[a1] - piv[a2]
        rows.append({"comparison": f"{a1} vs {a2}", "better_%": 100 * (d < -EPS).mean(),
                     "equal_%": 100 * (d.abs() <= EPS).mean(), "worse_%": 100 * (d > EPS).mean(),
                     "mean_relative_gain_%": 100 * ((piv[a2] - piv[a1]) / piv[a2]).mean()})
    out["paired"] = pd.DataFrame(rows)

    # Coffman-Sethi: jobs on LPT's critical machine
    lp = a[a["algorithm"] == "LPT"]
    out["lpt_k_critical"] = (lp.groupby("k_critical").agg(instances=("ratio", "size"), mean_ratio=("ratio", "mean"),
                                                         max_ratio=("ratio", "max")).reset_index())
    # runtime of exact solver
    out["exact_runtime"] = (inst.groupby(["m", "jobs_per_machine"])
                            .agg(mean_s=("runtime_s", "mean"), max_s=("runtime_s", "max"),
                                 proven_pct=("opt_proven", lambda s: 100 * s.mean())).reset_index())
    out["_long"] = h
    return out


# ----------------------------------------------------------------------------
# Experiment B
# ----------------------------------------------------------------------------
def summarize_B(b: pd.DataFrame) -> dict:
    b = b.copy()
    lpt_ms = b[b["algorithm"] == "LPT"].set_index("instance_id")["makespan"].rename("lpt")
    b = b.join(lpt_ms, on="instance_id")
    # Reference = best makespan known for the instance: the B&B result (stored in the opt column)
    # or a better schedule found by a GA run when B&B hit its time limit.
    ref = (b.groupby("instance_id").apply(lambda g: min(g["opt"].iloc[0], g["makespan"].min()), include_groups=False)
           .rename("ref"))
    b = b.join(ref, on="instance_id")
    improved = b.groupby("instance_id").apply(lambda g: g["makespan"].min() < g["opt"].iloc[0] - EPS,
                                               include_groups=False)
    b["ref_improved_by_ga"] = b["instance_id"].map(improved)
    b["ratio"] = b["makespan"] / b["ref"]
    b["cell"] = "m=" + b["m"].astype(str) + ", n=" + b["n"].astype(str)
    out = {}
    out["proven"] = (b.groupby("cell").agg(proven_pct=("opt_proven", lambda s: 100 * s.mean()),
                                           instances_where_ga_beat_bnb=("ref_improved_by_ga", lambda s: 0))
                     .reset_index())
    per_inst = b.groupby(["cell", "instance_id"])[["opt_proven", "ref_improved_by_ga"]].first().reset_index()
    out["proven"] = (per_inst.groupby("cell").agg(instances=("instance_id", "size"),
                                                  bnb_proven=("opt_proven", "sum"),
                                                  ga_beat_bnb_time_limited=("ref_improved_by_ga", "sum"))
                     .reset_index())

    def agg(g):
        return pd.Series({
            "runs": len(g),
            "mean_ratio": g["ratio"].mean(),
            "sd_ratio": g["ratio"].std(ddof=0),
            "max_ratio": g["ratio"].max(),
            "optimal_%": 100 * ((g["makespan"] - g["ref"]).abs() < EPS).mean(),
            "better_than_LPT_%": 100 * (g["makespan"] < g["lpt"] - EPS).mean(),
            "worse_than_LPT_%": 100 * (g["makespan"] > g["lpt"] + EPS).mean(),
            "mean_runtime_ms": 1000 * g["runtime_s"].mean(),
        })

    out["by_cell"] = b.groupby(["cell", "algorithm"]).apply(agg, include_groups=False).reset_index()
    out["overall"] = b.groupby("algorithm").apply(agg, include_groups=False).reset_index()
    # seed sensitivity: spread of results across seeds on the same instance
    ga = b[b["algorithm"].isin(["GA", "Hybrid GA"])]
    spread = ga.groupby(["algorithm", "instance_id"])["makespan"].agg(lambda s: s.max() - s.min())
    out["seed_spread"] = spread.groupby("algorithm").agg(["mean", "max"]).reset_index()
    out["_long"] = b
    return out


def histories(b: pd.DataFrame, instance_id: str) -> pd.DataFrame:
    """Per-generation best makespan for every GA run on one instance (from the 'extra' column)."""
    rows = []
    d = b[(b["instance_id"] == instance_id) & b["algorithm"].isin(["GA", "Hybrid GA"])]
    for _, r in d.iterrows():
        hist = str(r["extra"]).split("history=")[1].split("/")
        for gen, v in enumerate(hist):
            rows.append({"algorithm": r["algorithm"], "seed": r["run_seed"], "generation": gen, "best": float(v)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Experiments C and D
# ----------------------------------------------------------------------------
def summarize_C(c: pd.DataFrame) -> pd.DataFrame:
    return c[["instance_id", "dist", "m", "n", "algorithm", "makespan", "opt", "opt_proven", "ratio_opt", "bound"]]


def summarize_D(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iid, g in d.groupby("instance_id"):
        rnd = g[g["algorithm"] == "LS-random-order"]["makespan"]
        lpt_v = g[g["algorithm"] == "LPT"]["makespan"].iloc[0]
        spt_v = g[g["algorithm"] == "SPT"]["makespan"].iloc[0]
        opt = g[g["algorithm"] == "B&B (exact)"]["makespan"].iloc[0]
        proven = bool(g[g["algorithm"] == "B&B (exact)"]["opt_proven"].iloc[0])
        rows.append({
            "instance": iid, "n": g["n"].iloc[0], "m": g["m"].iloc[0], "orders": len(rnd),
            "opt": opt, "opt_proven": proven, "LPT": lpt_v, "SPT": spt_v,
            "random_min": rnd.min(), "random_median": rnd.median(), "random_max": rnd.max(),
            "random_mean_ratio": (rnd / opt).mean(),
            "orders_worse_than_LPT_%": 100 * (rnd > lpt_v).mean(),
            "orders_equal_LPT_%": 100 * (rnd == lpt_v).mean(),
            "orders_better_than_LPT_%": 100 * (rnd < lpt_v).mean(),
            "orders_optimal_%": 100 * (rnd == opt).mean(),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figures (matplotlib, for the report)
# ----------------------------------------------------------------------------
def make_figures(A, B, b_raw, C, D, d_raw, out: Path) -> list:
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.bbox": "tight"})
    out.mkdir(parents=True, exist_ok=True)
    files = []

    # F1: mean ratio vs n/m
    s = A["by_jobs_per_machine"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for a in HEURISTICS:
        d = s[s["algorithm"] == a]
        ax.plot(d["jobs_per_machine"], d["mean_ratio"], marker="o", lw=2, ms=5, color=ALGO_COLORS[a], label=a)
    ax.set_xscale("log")
    ax.set_xticks([2, 2.5, 3, 5, 10, 20])
    ax.set_xticklabels(["2", "2.5", "3", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("jobs per machine n/m (log scale)")
    ax.set_ylabel("mean Cmax / reference")
    ax.set_title("Experiment A: mean ratio to the optimum by jobs per machine")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.savefig(out / "fig1_ratio_vs_jobs_per_machine.png"); plt.close(fig); files.append("fig1_ratio_vs_jobs_per_machine.png")

    # F2: distribution of ratios (box) per algorithm
    h = A["_long"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    data = [h[h["algorithm"] == a]["ratio"] for a in HEURISTICS]
    bp = ax.boxplot(data, tick_labels=HEURISTICS, showfliers=True, patch_artist=True, widths=0.5,
                    flierprops=dict(marker=".", ms=3, alpha=0.4))
    for patch, a in zip(bp["boxes"], HEURISTICS):
        patch.set_facecolor(ALGO_COLORS[a]); patch.set_alpha(0.55); patch.set_edgecolor(ALGO_COLORS[a])
    for med in bp["medians"]:
        med.set_color("#191919")
    ax.set_ylabel("Cmax / reference")
    ax.set_title(f"Experiment A: ratio distribution over {h['instance_id'].nunique()} instances")
    fig.savefig(out / "fig2_ratio_boxplot.png"); plt.close(fig); files.append("fig2_ratio_boxplot.png")

    # F3: worst observed vs bound (by m)
    w = A["worst_vs_bound"]
    ms = sorted(w["m"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, a in zip(axes, ["LS", "LPT"]):
        d = w[w["algorithm"] == a].set_index("m").reindex(ms)
        ax.bar([str(m) for m in ms], d["max_ratio"] - 1, bottom=1, color=ALGO_COLORS[a], alpha=0.8, width=0.55,
               label="worst observed (random instances)")
        ax.scatter([str(m) for m in ms], d["bound"], marker="_", s=600, color="#191919", lw=2.5, label="proven bound")
        ax.set_title(a)
        ax.set_xlabel("machines m")
    axes[0].set_ylabel("Cmax / OPT")
    axes[0].set_ylim(1, 2.0)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Experiment A: worst observed ratio vs proven worst-case bound", y=1.03)
    fig.savefig(out / "fig3_worst_vs_bound.png"); plt.close(fig); files.append("fig3_worst_vs_bound.png")

    # F4: GA comparison
    bc = B["by_cell"]
    cells = list(dict.fromkeys(bc["cell"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.26
    for k, a in enumerate(["LPT", "GA", "Hybrid GA"]):
        d = bc[bc["algorithm"] == a].set_index("cell").reindex(cells)
        xs = [i + (k - 1) * width for i in range(len(cells))]
        ax.bar(xs, d["mean_ratio"] - 1, bottom=1, width=width, color=ALGO_COLORS[a], label=a,
               yerr=d["sd_ratio"], error_kw=dict(lw=0.8, capsize=2))
        if a == "Hybrid GA":
            for x, v in zip(xs, d["mean_ratio"]):
                ax.scatter([x], [v], color=ALGO_COLORS[a], s=22, zorder=3)
                ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(cells)
    ax.set_ylabel("mean Cmax / reference")
    ax.set_title("Experiment B: LPT vs GA vs hybrid GA (mean ± SD)")
    ax.legend(frameon=False, ncol=3)
    fig.savefig(out / "fig4_ga_comparison.png"); plt.close(fig); files.append("fig4_ga_comparison.png")

    # F5: convergence on the instance where the hybrid needed most generations
    # instance where LPT is furthest from the best known schedule (shows what search can add)
    bl = B["_long"]
    gap = bl[bl["algorithm"] == "LPT"].set_index("instance_id")
    iid = (gap["makespan"] / gap["ref"]).idxmax()
    hist = histories(b_raw, iid)
    row0 = b_raw[b_raw["instance_id"] == iid].iloc[0]
    lpt_v = b_raw[(b_raw["instance_id"] == iid) & (b_raw["algorithm"] == "LPT")]["makespan"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for a in ["GA", "Hybrid GA"]:
        for seed, g in hist[hist["algorithm"] == a].groupby("seed"):
            ax.step(g["generation"], g["best"], where="post", color=ALGO_COLORS[a],
                    alpha=0.6 if a == "GA" else 0.9, lw=1.2 if a == "GA" else 2.2,
                    label=a if seed == 0 else None, zorder=2 if a == "GA" else 3)
    ax.axhline(lpt_v, color=ALGO_COLORS["LPT"], ls=":", lw=1.5, label=f"LPT = {lpt_v:g}")
    ref_label = "optimum" if row0["opt_proven"] else "best known"
    ref_v = gap.loc[iid, "ref"]
    ax.axhline(ref_v, color=ALGO_COLORS["B&B (exact)"], lw=1.2, ls="--", label=f"{ref_label} = {ref_v:g}")
    ax.set_xlabel("generation"); ax.set_ylabel("best makespan so far")
    ax.set_title(f"Experiment B: convergence, 10 seeds each (n={row0['n']}, m={row0['m']})")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "fig5_ga_convergence.png"); plt.close(fig); files.append("fig5_ga_convergence.png")

    # F6: order study histograms
    fig, axes = plt.subplots(1, len(D), figsize=(3.0 * len(D), 3.0))
    for ax, (_, r) in zip(axes, D.iterrows()):
        g = d_raw[(d_raw["instance_id"] == r["instance"]) & (d_raw["algorithm"] == "LS-random-order")]["makespan"]
        ax.hist(g, bins=20, color=ALGO_COLORS["LS"], alpha=0.75, edgecolor="white")
        ax.axvline(r["LPT"], color=ALGO_COLORS["LPT"], lw=2.5, label="LPT")
        ax.axvline(r["SPT"], color=ALGO_COLORS["SPT"], lw=2.5, label="SPT")
        ax.axvline(r["opt"], color=ALGO_COLORS["B&B (exact)"], lw=1.2, ls="--", label="optimum" if r["opt_proven"] else "best known")
        ax.set_title(f"n={r['n']}, m={r['m']}", fontsize=9)
        ax.set_xlabel("makespan")
    axes[0].set_ylabel("random orders")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Experiment D: list scheduling on 200 random orders of the same jobs", y=1.06)
    fig.savefig(out / "fig6_order_effect.png"); plt.close(fig); files.append("fig6_order_effect.png")

    # F7: tight instances vs bounds
    c = C
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    mm = sorted(c["m"].unique())
    ax.plot(mm, [2 - 1 / m for m in mm], color=ALGO_COLORS["LS"], lw=2, label="LS bound 2 - 1/m")
    ax.plot(mm, [4 / 3 - 1 / (3 * m) for m in mm], color=ALGO_COLORS["LPT"], lw=2, label="LPT bound 4/3 - 1/(3m)")
    ls_t = c[(c["dist"] == "LS-tight") & (c["algorithm"] == "LS")].sort_values("m")
    lpt_t = c[(c["dist"] == "LPT-tight") & (c["algorithm"] == "LPT")].sort_values("m")
    ax.scatter(ls_t["m"], ls_t["ratio_opt"], facecolors="none", edgecolors=ALGO_COLORS["LS"], s=50, lw=1.6,
               label="LS on its tight instance (measured)", zorder=3)
    ax.scatter(lpt_t["m"], lpt_t["ratio_opt"], marker="D", facecolors="none", edgecolors=ALGO_COLORS["LPT"], s=40,
               lw=1.6, label="LPT on its tight instance (measured)", zorder=3)
    ax.set_xlabel("machines m"); ax.set_ylabel("Cmax / OPT")
    ax.set_title("Experiment C: worst-case instances reach the bounds exactly")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "fig7_tight_instances.png"); plt.close(fig); files.append("fig7_tight_instances.png")

    # F8: runtime vs n
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    allA = _with_reference(load("A"))
    for a in HEURISTICS + ["B&B (exact)"]:
        d = allA[allA["algorithm"] == a].groupby("n")["runtime_s"].mean()
        ax.plot(d.index, d.values * 1000, marker="o", ms=3, lw=1.6, color=ALGO_COLORS[a], label=a)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of jobs n"); ax.set_ylabel("mean runtime (ms, log)")
    ax.set_title("Experiment A: runtime by instance size")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(out / "fig8_runtime.png"); plt.close(fig); files.append("fig8_runtime.png")
    return files


def main():
    out = RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    a_raw, b_raw, c_raw, d_raw = (load(x) for x in "ABCD")
    A = summarize_A(a_raw)
    B = summarize_B(b_raw)
    C = summarize_C(c_raw)
    D = summarize_D(d_raw)
    for k, v in A.items():
        if not k.startswith("_"):
            v.to_csv(out / f"A_{k}.csv", index=False)
    for k, v in B.items():
        if not k.startswith("_"):
            v.to_csv(out / f"B_{k}.csv", index=False)
    C.to_csv(out / "C_tight.csv", index=False)
    D.to_csv(out / "D_order_effect.csv", index=False)
    files = make_figures(A, B, b_raw, C, D, d_raw, RESULTS / "figures")

    with open(RESULTS / "summary.md", "w") as f:
        f.write("# Experiment summary (generated by experiments/analysis.py)\n\n")
        for title, df in [("A coverage", A["coverage"]), ("A overall (all instances)", A["overall"]),
                          ("A overall (proven-optimal instances only)", A["overall_proven_only"]),
                          ("A paired comparisons", A["paired"]), ("A by distribution", A["by_distribution"]),
                          ("A by jobs per machine", A["by_jobs_per_machine"]), ("A by m", A["by_m"]),
                          ("A worst vs bound", A["worst_vs_bound"]), ("A LPT jobs on critical machine", A["lpt_k_critical"]),
                          ("A exact solver", A["exact_runtime"]), ("B proven", B["proven"]), ("B overall", B["overall"]),
                          ("B by cell", B["by_cell"]), ("B seed spread", B["seed_spread"]),
                          ("C tight", C), ("D order effect", D)]:
            f.write(f"## {title}\n\n{df.to_markdown(index=False, floatfmt='.4f')}\n\n")
    print("wrote", out, "and figures:", files)


if __name__ == "__main__":
    main()
