"""Plotly figures for the Streamlit app.

Conventions: one colour per algorithm (app_logic.ALGO_COLORS) used everywhere;
jobs in Gantt charts are shaded by length on one blue scale (light = short,
dark = long) so the effect of sorting is visible; thin marks, light grid.
"""
from __future__ import annotations

import plotly.graph_objects as go

from app_logic import ALGO_COLORS, ALGO_ORDER

GRID = "rgba(128,128,128,0.18)"
FONT = dict(size=13)


def _layout(fig, title=None, height=360, **kw):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      font=FONT, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), **kw)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def gantt(schedule, lb=None, title=None, pmax_all=None):
    """Horizontal bars: one row per machine, one bar per job (start -> end)."""
    rows = schedule.gantt()
    m = schedule.instance.m
    pmax = pmax_all or max(schedule.instance.p, default=1)
    fig = go.Figure()
    if rows:
        fig.add_trace(go.Bar(
            y=[f"M{r['machine'] + 1}" for r in rows],
            x=[r["p"] for r in rows],
            base=[r["start"] for r in rows],
            orientation="h",
            marker=dict(color=[r["p"] for r in rows], colorscale="Blues", cmin=0, cmax=pmax,
                        line=dict(color="white", width=2)),
            text=[f"J{r['job']} ({r['p']})" for r in rows],
            textposition="inside", insidetextanchor="middle",
            hovertemplate="Job %{customdata[0]}<br>p = %{x}<br>start %{base} → end %{customdata[1]}<extra></extra>",
            customdata=[[r["job"], r["end"]] for r in rows],
            showlegend=False,
        ))
    cmax = schedule.makespan
    fig.add_vline(x=cmax, line=dict(color="#ec4647", width=2), annotation_text=f"Cmax = {cmax:g}",
                  annotation_position="top")
    if lb is not None and lb < cmax:
        fig.add_vline(x=lb, line=dict(color="gray", width=1.5, dash="dash"), annotation_text=f"LB = {lb:g}",
                      annotation_position="bottom")
    _layout(fig, title, height=max(180, 46 * m + 90), bargap=0.25)
    fig.update_yaxes(categoryorder="array", categoryarray=[f"M{i + 1}" for i in range(m)][::-1], showgrid=False)
    fig.update_xaxes(title="time", rangemode="tozero")
    return fig


def makespan_bars(table, lb, opt=None):
    """Makespan per algorithm with LB (and proven OPT) as reference lines."""
    fig = go.Figure(go.Bar(
        x=table["Algorithm"], y=table["Makespan"],
        marker=dict(color=[ALGO_COLORS[a] for a in table["Algorithm"]]),
        text=[f"{v:g}" for v in table["Makespan"]], textposition="outside",
        hovertemplate="%{x}: Cmax = %{y}<extra></extra>", showlegend=False))
    fig.add_hline(y=lb, line=dict(color="gray", dash="dash", width=1.5), annotation_text=f"lower bound {lb:g}",
                  annotation_position="bottom right")
    if opt is not None and opt != lb:
        fig.add_hline(y=opt, line=dict(color="#6a4ce2", width=1.5), annotation_text=f"optimum {opt:g}",
                      annotation_position="top right")
    lo = 0.85 * lb if lb else 0
    _layout(fig, "Makespan by algorithm (lower is better)", height=360)
    fig.update_yaxes(range=[lo, 1.08 * max(table["Makespan"].max(), lb)], title="makespan")
    return fig


def ratio_vs_bound(table):
    """Achieved ratio (vs OPT if known, else vs LB) next to the proven worst-case bound."""
    use_opt = table["Cmax / OPT"].notna().all()
    col = "Cmax / OPT" if use_opt else "Cmax / LB"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=table["Algorithm"], y=table[col], name=f"achieved ({col})",
                         marker=dict(color=[ALGO_COLORS[a] for a in table["Algorithm"]]),
                         hovertemplate="%{x}: %{y:.4f}<extra>achieved</extra>"))
    has_bound = table["Proven bound"].notna()
    fig.add_trace(go.Scatter(x=table["Algorithm"][has_bound], y=table["Proven bound"][has_bound],
                             mode="markers", name="proven worst-case bound",
                             marker=dict(symbol="line-ew", size=34, line=dict(width=3, color="#191919")),
                             hovertemplate="%{x}: bound %{y:.4f}<extra></extra>"))
    _layout(fig, "Achieved ratio vs proven guarantee", height=360)
    fig.update_yaxes(range=[0.95, max(2.05, float(table[col].max()) + 0.05)], title="ratio (1 = optimal)")
    return fig


def load_strip(results, lb):
    """One row per algorithm, one dot per machine load: the spread shows the imbalance."""
    fig = go.Figure()
    for name in ALGO_ORDER:
        if name not in results:
            continue
        loads = results[name].loads
        fig.add_trace(go.Scatter(x=loads, y=[name] * len(loads), mode="markers", name=name,
                                 marker=dict(color=ALGO_COLORS[name], size=11, line=dict(color="white", width=2)),
                                 hovertemplate=f"{name}: load %{{x}}<extra></extra>", showlegend=False))
    fig.add_vline(x=lb, line=dict(color="gray", dash="dash", width=1.5), annotation_text=f"LB {lb:g}")
    _layout(fig, "Machine loads (each dot = one machine)", height=60 + 40 * len(results))
    fig.update_xaxes(title="load")
    fig.update_yaxes(categoryorder="array", categoryarray=[a for a in ALGO_ORDER if a in results][::-1])
    return fig


def convergence(results, lb=None, opt=None, lpt_value=None):
    """Best makespan per generation for the GA variants."""
    fig = go.Figure()
    for name in ("GA", "Hybrid GA"):
        if name in results:
            h = results[name].meta.get("history", [])
            fig.add_trace(go.Scatter(x=list(range(len(h))), y=h, mode="lines", name=name,
                                     line=dict(color=ALGO_COLORS[name], width=2, shape="hv"),
                                     hovertemplate=f"{name} gen %{{x}}: %{{y}}<extra></extra>"))
    if lpt_value is not None:
        fig.add_hline(y=lpt_value, line=dict(color=ALGO_COLORS["LPT"], width=1.5, dash="dot"),
                      annotation_text=f"LPT {lpt_value:g}", annotation_position="top right")
    if opt is not None:
        fig.add_hline(y=opt, line=dict(color=ALGO_COLORS["B&B (exact)"], width=1.5),
                      annotation_text=f"optimum {opt:g}", annotation_position="bottom right")
    elif lb is not None:
        fig.add_hline(y=lb, line=dict(color="gray", width=1.5, dash="dash"), annotation_text=f"LB {lb:g}",
                      annotation_position="bottom right")
    _layout(fig, "GA convergence: best makespan per generation", height=360)
    fig.update_xaxes(title="generation")
    fig.update_yaxes(title="best makespan")
    return fig


def order_histogram(study, lpt_value, spt_value, opt=None, lb=None):
    fig = go.Figure(go.Histogram(x=study["makespan"], marker=dict(color=ALGO_COLORS["LS"], line=dict(color="white", width=1)),
                                 name="LS, random orders", hovertemplate="Cmax %{x}: %{y} orders<extra></extra>"))
    fig.add_vline(x=lpt_value, line=dict(color=ALGO_COLORS["LPT"], width=3), annotation_text=f"LPT {lpt_value:g}",
                  annotation_position="top")
    fig.add_vline(x=spt_value, line=dict(color=ALGO_COLORS["SPT"], width=3), annotation_text=f"SPT {spt_value:g}",
                  annotation_position="top")
    ref, label = (opt, "optimum") if opt is not None else (lb, "LB")
    if ref is not None:
        fig.add_vline(x=ref, line=dict(color=ALGO_COLORS["B&B (exact)"], width=1.5, dash="dash"),
                      annotation_text=f"{label} {ref:g}", annotation_position="bottom")
    _layout(fig, "Same jobs, different orders: list-scheduling makespan", height=380, bargap=0.05)
    fig.update_xaxes(title="makespan")
    fig.update_yaxes(title="number of random orders")
    return fig


def bounds_curves(df):
    fig = go.Figure()
    specs = [("LS bound 2 - 1/m", ALGO_COLORS["LS"], "solid"),
             ("LPT bound 4/3 - 1/(3m)", ALGO_COLORS["LPT"], "solid"),
             ("MULTIFIT bound 13/11 (+2^-k)", ALGO_COLORS["MULTIFIT"], "dash")]
    for col, color, dash in specs:
        fig.add_trace(go.Scatter(x=df["m"], y=df[col], mode="lines", name=col, line=dict(color=color, width=2, dash=dash)))
    fig.add_trace(go.Scatter(x=df["m"], y=df["LS on LS-tight"], mode="markers", name="LS on its worst case (measured)",
                             marker=dict(color=ALGO_COLORS["LS"], size=10, symbol="circle-open", line=dict(width=2))))
    fig.add_trace(go.Scatter(x=df["m"], y=df["LPT on LPT-tight"], mode="markers", name="LPT on its worst case (measured)",
                             marker=dict(color=ALGO_COLORS["LPT"], size=10, symbol="diamond-open", line=dict(width=2))))
    _layout(fig, "Worst-case guarantees vs number of machines", height=400)
    fig.update_xaxes(title="machines m", dtick=1)
    fig.update_yaxes(title="worst-case ratio Cmax / OPT")
    return fig


# ----------------------------------------------------------------------------
# Experiment-result figures
# ----------------------------------------------------------------------------
def ratio_by_jobs_per_machine(summary, value_col="mean_ratio", title=None):
    """summary: rows (algorithm, jobs_per_machine, mean_ratio, ...)."""
    fig = go.Figure()
    for name in ALGO_ORDER:
        d = summary[summary["algorithm"] == name]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["jobs_per_machine"], y=d[value_col], mode="lines+markers", name=name,
                                 line=dict(color=ALGO_COLORS[name], width=2), marker=dict(size=8),
                                 hovertemplate=f"{name}, n/m=%{{x}}: %{{y:.4f}}<extra></extra>"))
    _layout(fig, title or "Mean ratio to optimum vs jobs per machine", height=400)
    fig.update_xaxes(title="jobs per machine n/m", type="log", tickvals=[2, 2.5, 3, 5, 10, 20])
    fig.update_yaxes(title="mean Cmax / OPT")
    return fig


def ratio_box(df, title):
    fig = go.Figure()
    for name in ALGO_ORDER:
        d = df[df["algorithm"] == name]
        if d.empty:
            continue
        fig.add_trace(go.Box(y=d["ratio"], name=name, marker=dict(color=ALGO_COLORS[name]),
                             line=dict(color=ALGO_COLORS[name]), boxpoints="outliers", showlegend=False))
    _layout(fig, title, height=400)
    fig.update_yaxes(title="Cmax / best reference")
    return fig


def ga_comparison(summary):
    fig = go.Figure()
    for name in ("LPT", "GA", "Hybrid GA"):
        d = summary[summary["algorithm"] == name]
        if d.empty:
            continue
        fig.add_trace(go.Bar(x=d["cell"], y=d["mean_ratio"], name=name, marker=dict(color=ALGO_COLORS[name]),
                             error_y=dict(type="data", array=d.get("sd_ratio"), visible=True, thickness=1),
                             hovertemplate=f"{name} %{{x}}: %{{y:.4f}}<extra></extra>"))
    _layout(fig, "LPT vs GA vs hybrid GA (mean ratio to best reference)", height=400, barmode="group")
    fig.update_yaxes(title="mean ratio", rangemode="normal")
    return fig
