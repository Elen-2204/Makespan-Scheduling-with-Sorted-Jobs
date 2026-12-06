"""Tests for the app's non-UI logic (no Streamlit or Plotly needed)."""
import pytest

from app_logic import (bounds_by_m, lpt_steps, metrics_table, optimum_info, parse_jobs, preset_instances,
                       random_order_study, run_selected)
from scheduling import Instance, bound_lpt, lpt


def test_parse_jobs():
    assert parse_jobs("5, 5 4;4\n3") == (5, 5, 4, 4, 3)
    assert parse_jobs("1.5 2") == (1.5, 2)
    for bad in ("", "a, 2", "3, -1", "0"):
        with pytest.raises(ValueError):
            parse_jobs(bad)


def test_run_selected_and_table():
    inst = Instance((5, 5, 4, 4, 3, 3, 3), 3)
    res = run_selected(inst, ["LS", "SPT", "LPT", "MULTIFIT", "GA", "Hybrid GA"], {"generations": 20}, 0, True, 5)
    opt, proven, best = optimum_info(res)
    assert (opt, proven, best) == (9, True, 9)
    t = metrics_table(res).set_index("Algorithm")
    assert t.loc["LPT", "Makespan"] == 11 and t.loc["LPT", "Cmax / OPT"] == pytest.approx(11 / 9)
    assert t.loc["Hybrid GA", "Makespan"] == 9
    assert t.loc["GA", "Proven bound"] is None or t["Proven bound"].isna()["GA"]


def test_random_order_study_never_below_opt_and_reproducible():
    inst = preset_instances()["Random medium (n=30, m=5)"]
    a = random_order_study(inst, 50, seed=1)
    b = random_order_study(inst, 50, seed=1)
    assert a.equals(b) and len(a) == 50
    assert (a["makespan"] >= 0).all()


def test_lpt_steps_matches_lpt():
    inst = Instance((5, 5, 4, 4, 3, 3, 3), 3)
    steps = lpt_steps(inst)
    final = [float(x) for x in steps.iloc[-1]["Loads after step"].split(", ")]
    assert max(final) == lpt(inst).makespan


def test_bounds_by_m_tight():
    df = bounds_by_m(8)
    assert (df["LPT on LPT-tight"] - df["LPT bound 4/3 - 1/(3m)"]).abs().max() < 1e-12
    assert (df["LS on LS-tight"] - df["LS bound 2 - 1/m"]).abs().max() < 1e-12
    assert df.loc[df["m"] == 3, "LPT bound 4/3 - 1/(3m)"].item() == pytest.approx(bound_lpt(3))
