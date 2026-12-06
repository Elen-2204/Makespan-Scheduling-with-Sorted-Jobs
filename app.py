"""Interactive demo: Makespan Scheduling with Sorted Jobs (P || Cmax).

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import app_figures as F
from app_logic import (ALGO_ORDER, bounds_by_m, lb_table, lpt_steps, metrics_table, optimum_info, parse_jobs,
                       preset_instances, random_order_study, run_selected)
from scheduling import (DISTRIBUTIONS, Instance, bound_lpt, branch_and_bound, graham_ls_tight, graham_lpt_tight,
                        lower_bound, lpt, ls, random_instance, spt)

RESULTS = Path(__file__).parent / "results"

st.set_page_config(page_title="Makespan scheduling with sorted jobs", layout="wide")

st.sidebar.title("Makespan scheduling")
st.sidebar.caption("P || Cmax: n jobs, m identical machines, minimise the finishing time of the last machine.")
page = st.sidebar.radio("Page", ["1. Scheduler", "2. Why sorting matters", "3. Worst cases and bounds",
                                 "4. Experiment results"])


# ----------------------------------------------------------------------------
# Shared instance builder
# ----------------------------------------------------------------------------
def instance_picker(key: str) -> Instance | None:
    st.subheader("Instance")
    source = st.radio("Jobs from", ["Preset", "Random", "Type my own"], horizontal=True, key=f"{key}_src")
    if source == "Preset":
        presets = preset_instances()
        name = st.selectbox("Preset", list(presets), key=f"{key}_preset")
        inst = presets[name]
    elif source == "Random":
        c1, c2, c3, c4 = st.columns(4)
        n = c1.number_input("jobs n", 1, 500, 30, key=f"{key}_n")
        m = c2.number_input("machines m", 1, 50, 5, key=f"{key}_m")
        dist = c3.selectbox("distribution", list(DISTRIBUTIONS), key=f"{key}_dist",
                            help="\n".join(f"{k}: {v[0]}" for k, v in DISTRIBUTIONS.items()))
        seed = c4.number_input("seed", 0, 10**6, 1, key=f"{key}_seed")
        inst = random_instance(int(n), int(m), dist, int(seed))
    else:
        c1, c2 = st.columns([4, 1])
        text = c1.text_input("processing times (comma or space separated)", "5, 5, 4, 4, 3, 3, 3", key=f"{key}_txt")
        m = c2.number_input("machines m", 1, 50, 3, key=f"{key}_mm")
        try:
            inst = Instance(parse_jobs(text), int(m), "custom")
        except ValueError as e:
            st.error(str(e))
            return None
    p = inst.p
    st.caption(f"n = {inst.n} jobs, m = {inst.m} machines, total work P = {inst.total:g}, "
               f"lower bound LB = {lower_bound(inst):g}. "
               f"Jobs: {', '.join(f'{x:g}' for x in p[:40])}{' …' if inst.n > 40 else ''}")
    return inst


# ----------------------------------------------------------------------------
# Page 1: scheduler
# ----------------------------------------------------------------------------
if page.startswith("1"):
    st.title("Scheduler")
    inst = instance_picker("p1")
    if inst is not None and inst.n > 0:
        st.subheader("Algorithms")
        c1, c2 = st.columns([3, 2])
        chosen = c1.multiselect("Run", [a for a in ALGO_ORDER if a != "B&B (exact)"],
                                default=["LS", "SPT", "LPT", "MULTIFIT", "GA", "Hybrid GA"])
        exact = c2.checkbox("Compute the optimum (branch-and-bound)", value=inst.n <= 60)
        tl = c2.slider("time limit for the exact solver (s)", 0.5, 30.0, 3.0, 0.5, disabled=not exact)
        with st.expander("Genetic algorithm parameters"):
            g1, g2, g3, g4 = st.columns(4)
            ga_params = dict(pop_size=g1.slider("population", 10, 200, 50, 10),
                             generations=g2.slider("generations", 10, 1000, 200, 10),
                             crossover_rate=g3.slider("crossover rate", 0.0, 1.0, 0.9, 0.05),
                             mutation_rate=g4.slider("mutation rate per job (0 = 1/n)", 0.0, 0.2, 0.0, 0.005) or None,
                             stop_at_lower_bound=st.checkbox("stop when the lower bound is reached", True))
            ga_seed = st.number_input("GA seed", 0, 10**6, 0)

        with st.spinner("Running…"):
            results = run_selected(inst, chosen, ga_params, int(ga_seed), exact, tl)
        if not results:
            st.info("Choose at least one algorithm.")
            st.stop()
        lb = lower_bound(inst)
        opt, proven, best = optimum_info(results)
        table = metrics_table(results)

        if exact:
            if proven:
                st.success(f"Optimal makespan OPT = {opt:g} (proven by branch-and-bound).")
            else:
                st.warning(f"Exact solver hit the time limit. Best known makespan = {best:g}; "
                           f"LB = {lb:g}, so OPT is between {lb:g} and {best:g}.")

        st.dataframe(table.style.format({"Makespan": "{:g}", "Cmax / OPT": "{:.4f}", "Cmax / LB": "{:.4f}",
                                         "Proven bound": "{:.4f}", "Imbalance": "{:.4f}",
                                         "Utilization %": "{:.1f}", "Idle time": "{:g}", "Runtime (ms)": "{:.2f}"},
                                        na_rep="–"),
                     hide_index=True, width="stretch")

        c1, c2 = st.columns(2)
        c1.plotly_chart(F.makespan_bars(table, lb, opt), width="stretch")
        c2.plotly_chart(F.ratio_vs_bound(table), width="stretch")

        st.subheader("Gantt charts")
        st.caption("Darker blue = longer job. The red line is the makespan, the dashed line the lower bound.")
        names = [a for a in ALGO_ORDER if a in results]
        cols = st.columns(2)
        for k, name in enumerate(names):
            cols[k % 2].plotly_chart(F.gantt(results[name], lb, f"{name}: Cmax = {results[name].makespan:g}",
                                             max(inst.p)), width="stretch")

        st.plotly_chart(F.load_strip(results, lb), width="stretch")

        if any(a in results for a in ("GA", "Hybrid GA")):
            st.plotly_chart(F.convergence(results, lb, opt, results["LPT"].makespan if "LPT" in results
                                          else lpt(inst).makespan), width="stretch")
            for a in ("GA", "Hybrid GA"):
                if a in results:
                    meta = results[a].meta
                    st.caption(f"{a}: {meta['generations_run']} generations, {meta['evaluations']} evaluations"
                               f"{', stopped at the lower bound' if meta.get('stopped_at_lower_bound') else ''}.")

        with st.expander("Lower bounds on OPT"):
            st.dataframe(lb_table(inst), hide_index=True)
            st.markdown("Any schedule with makespan equal to LB is optimal.")


# ----------------------------------------------------------------------------
# Page 2: why sorting matters
# ----------------------------------------------------------------------------
elif page.startswith("2"):
    st.title("Why sorting matters")
    st.markdown("Same jobs, same machines, same greedy rule (*next job → least-loaded machine*). "
                "Only the **order of the job list** changes.")
    inst = instance_picker("p2")
    if inst is not None and inst.n > 0:
        orders = st.slider("number of random orders", 50, 2000, 300, 50)
        seed = st.number_input("seed for the random orders", 0, 10**6, 0)
        study = random_order_study(inst, orders, int(seed))
        lpt_s, spt_s, ls_s = lpt(inst), spt(inst), ls(inst)
        exact = branch_and_bound(inst, time_limit=3.0)
        opt = exact.makespan if exact.meta["optimal"] else None
        lb = lower_bound(inst)
        st.plotly_chart(F.order_histogram(study, lpt_s.makespan, spt_s.makespan, opt, lb), width="stretch")
        worse = (study["makespan"] > lpt_s.makespan).mean() * 100
        better = (study["makespan"] < lpt_s.makespan).mean() * 100
        c = st.columns(4)
        c[0].metric("LPT (sorted, largest first)", f"{lpt_s.makespan:g}")
        c[1].metric("SPT (smallest first)", f"{spt_s.makespan:g}")
        c[2].metric("Random orders: median", f"{study['makespan'].median():g}")
        c[3].metric("Optimum" if opt is not None else "Lower bound", f"{opt if opt is not None else lb:g}")
        st.markdown(f"Random orders worse than LPT: **{worse:.1f}%**; better than LPT: **{better:.1f}%**.")

        st.subheader("LPT step by step")
        st.dataframe(lpt_steps(inst), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(F.gantt(spt_s, lb, f"SPT: Cmax = {spt_s.makespan:g}", max(inst.p)), width="stretch")
        c2.plotly_chart(F.gantt(lpt_s, lb, f"LPT: Cmax = {lpt_s.makespan:g}", max(inst.p)), width="stretch")
        st.info("Why: the error of the greedy rule comes from the **last job placed**. "
                "Unsorted, it can be the longest job; sorted, it is the shortest one, so it can stick out only a little.")


# ----------------------------------------------------------------------------
# Page 3: worst cases and bounds
# ----------------------------------------------------------------------------
elif page.startswith("3"):
    st.title("Worst cases and proven bounds")
    st.markdown(r"""
**List scheduling (any order)**: $C_{\max} \le (2 - \tfrac{1}{m})\,OPT$ (Graham 1966).
**LPT (sorted, largest first)**: $C_{\max} \le (\tfrac{4}{3} - \tfrac{1}{3m})\,OPT$ (Graham 1969).
Both bounds are **tight**: the instances below reach them exactly.""")
    m = st.slider("machines m", 2, 8, 3)
    tab1, tab2 = st.tabs(["Worst case for LPT", "Worst case for unsorted order"])
    with tab1:
        inst = graham_lpt_tight(m)
        st.caption(f"Jobs: two each of {2 * m - 1}…{m + 1}, plus three of {m}: {', '.join(map(str, inst.p))}")
        a, o = lpt(inst), branch_and_bound(inst, time_limit=10)
        c1, c2 = st.columns(2)
        c1.plotly_chart(F.gantt(a, None, f"LPT: Cmax = {a.makespan}", max(inst.p)), width="stretch")
        c2.plotly_chart(F.gantt(o, None, f"Optimal: Cmax = {o.makespan}", max(inst.p)), width="stretch")
        st.metric("ratio LPT / OPT", f"{a.makespan / o.makespan:.4f}", help="equals 4/3 - 1/(3m)")
        st.caption(f"Bound 4/3 - 1/(3m) for m = {m}: {bound_lpt(m):.4f}")
    with tab2:
        inst = graham_ls_tight(m)
        st.caption(f"{m * (m - 1)} unit jobs, then one job of length {m}.")
        a, b = ls(inst), lpt(inst)
        c1, c2 = st.columns(2)
        c1.plotly_chart(F.gantt(a, None, f"Unsorted (LS): Cmax = {a.makespan}", max(inst.p)), width="stretch")
        c2.plotly_chart(F.gantt(b, None, f"Sorted (LPT): Cmax = {b.makespan} = OPT", max(inst.p)), width="stretch")
        st.metric("ratio LS / OPT", f"{a.makespan / m:.4f}", help="equals 2 - 1/m")
    st.plotly_chart(F.bounds_curves(bounds_by_m(12)), width="stretch")


# ----------------------------------------------------------------------------
# Page 4: experiment results
# ----------------------------------------------------------------------------
else:
    st.title("Experiment results")
    if not (RESULTS / "expA.csv").exists():
        st.warning("No results found. Run `python -m experiments.run_experiments` and then "
                   "`python -m experiments.analysis` first.")
        st.stop()
    from experiments.analysis import load, summarize_A, summarize_B, summarize_D

    @st.cache_data
    def get_summaries():
        return summarize_A(load("A")), summarize_B(load("B")), summarize_D(load("D"))

    A, B, D = get_summaries()
    cov = A["coverage"].iloc[0]
    st.caption(f"Experiment A: {int(cov['instances'])} random instances; optimum proven for "
               f"{int(cov['proven_optimal'])} ({cov['proven_share_%']:.1f}%). Where it was not proven, the "
               f"reference is the best known makespan, so the ratio is a lower estimate.")
    st.subheader("Sorted vs unsorted, by jobs per machine")
    st.plotly_chart(F.ratio_by_jobs_per_machine(A["by_jobs_per_machine"]), width="stretch")
    st.dataframe(A["overall"].round(4), hide_index=True, width="stretch")
    st.subheader("Paired comparison on the same instances")
    st.dataframe(A["paired"].round(2), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(F.ratio_box(A["_long"], "Ratio distribution (experiment A)"), width="stretch")
    with c2:
        st.markdown("**Worst observed ratio vs proven bound** (proven-optimal instances)")
        st.dataframe(A["worst_vs_bound"].round(4), hide_index=True, width="stretch", height=330)
    st.subheader("Genetic algorithms (experiment B)")
    st.plotly_chart(F.ga_comparison(B["by_cell"]), width="stretch")
    st.dataframe(B["by_cell"].round(4), hide_index=True, width="stretch")
    st.subheader("Effect of job order (experiment D)")
    st.dataframe(D.round(3), hide_index=True, width="stretch")
    figs = sorted((RESULTS / "figures").glob("*.png")) if (RESULTS / "figures").exists() else []
    if figs:
        with st.expander("Report figures (PNG)"):
            for fpath in figs:
                st.image(str(fpath), caption=fpath.name)
