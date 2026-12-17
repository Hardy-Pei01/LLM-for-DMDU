"""
Harness for the electricity market problem figures.

Runs the eight LLM-produced implementations -- market_1 ... market_4 from the
comprehensive-description sub-case and brief_1 ... brief_4 from the brief one --
N_REPS times at each shortfall penalty level, and plots the mean and
standard-deviation envelope.

Differences from market_utils1.py, and why:

  1. Every run gets its own seed. market_utils1.py called np.random.seed(4521)
     once per penalty level and relied on the global stream for all 80 runs.
     That works for the five implementations that draw from np.random, but three
     of the eight build their own Generator:

         market_2  simulate_unified_model2(..., random_seed=0)
         brief_2   simulate_unified_model6(..., seed=42)
         brief_1   np.random.default_rng(uncertainties.get("seed", None))

     Called positionally with three arguments, market_2 and brief_2 fall back to
     their fixed defaults, so all ten of their repetitions were the same run
     repeated; brief_1 drew fresh OS entropy and was not reproducible at all. Of
     the 80 series, 62 were distinct and 10 were irreproducible. seed_for()
     below routes a per-run seed to whichever mechanism each implementation
     uses, so all 80 are distinct and the whole figure is reproducible.

  2. The eight are called through a table rather than eight copy-pasted loops.

  3. All four panels are produced in one pass and written to file.

Seeds do not depend on the penalty level, so the three curves in Figure 5d share
their inflow realisations and remain directly comparable, as they were before.
"""

import inspect
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Market_brief"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from market_1 import simulate_unified_model1
from market_2 import simulate_unified_model2
from market_3 import simulate_unified_model3
from market_4 import simulate_unified_model4
from brief_1 import simulate_unified_model5
from brief_2 import simulate_unified_model6
from brief_3 import simulate_unified_model7
from brief_4 import simulate_unified_model8

HERE = Path(__file__).resolve().parent

IMPLEMENTATIONS = [
    ("market_1", simulate_unified_model1),
    ("market_2", simulate_unified_model2),
    ("market_3", simulate_unified_model3),
    ("market_4", simulate_unified_model4),
    ("brief_1", simulate_unified_model5),
    ("brief_2", simulate_unified_model6),
    ("brief_3", simulate_unified_model7),
    ("brief_4", simulate_unified_model8),
]

SEED = 4521
N_REPS = 10

# Implementations that take their seed as a keyword argument rather than from
# the global np.random stream. brief_1 reads it out of the uncertainty dict.
SEED_KWARG = {"market_2": "random_seed", "brief_2": "seed"}
SEED_IN_UNCERTAINTIES = {"brief_1"}


def seed_for(impl_index, rep):
    return SEED + 1000 * impl_index + rep


def call(name, simulate, impl_index, rep, decisions, uncertainties, constants):
    """Invoke one implementation with a per-run seed, whichever way it takes one."""
    seed = seed_for(impl_index, rep)
    np.random.seed(seed)

    unc = dict(uncertainties)
    if name in SEED_IN_UNCERTAINTIES:
        unc["seed"] = seed

    kwargs = {}
    kwarg = SEED_KWARG.get(name)
    if kwarg:
        if kwarg not in inspect.signature(simulate).parameters:
            raise RuntimeError(f"{name}: expected a '{kwarg}' parameter")
        kwargs[kwarg] = seed

    return simulate(decisions, unc, constants, **kwargs)


def run_all(q_u, wind_bids, uncertainties, constants):
    """Return dicts of {implementation: array (N_REPS, 24)} for each series."""
    decisions = {"wind_bids": list(wind_bids), "q_u": q_u}
    prices, revenues, dispatches = {}, {}, {}

    for impl_index, (name, simulate) in enumerate(IMPLEMENTATIONS):
        p, r, d = [], [], []
        for rep in range(N_REPS):
            clear, revenue, dispatch = call(
                name, simulate, impl_index, rep, decisions, uncertainties, constants)
            p.append(np.asarray(clear, dtype=float))
            r.append(np.asarray(revenue, dtype=float))
            d.append(np.asarray(dispatch, dtype=float))
        prices[name], revenues[name], dispatches[name] = (
            np.vstack(p), np.vstack(r), np.vstack(d))

    return prices, revenues, dispatches


def pool(series_by_impl):
    return np.vstack([series_by_impl[name] for name, _ in IMPLEMENTATIONS])


def envelope_diagram(series_by_impl, y_label, outfile=None):
    """Single-penalty panel, matching Figures 5a-5c."""
    frame = pd.DataFrame(pool(series_by_impl))
    mean_list, std_list = frame.mean(), frame.std()
    time_steps = np.arange(frame.shape[1])

    plt.figure()
    plt.plot(time_steps, mean_list, label="Mean", color="red")
    plt.fill_between(time_steps, mean_list - std_list, mean_list + std_list,
                     color="blue", alpha=0.2, label="Standard deviation")
    plt.xlabel("Time steps", size=14)
    plt.ylabel(y_label, size=14)
    plt.title("", size=14)
    plt.legend(fontsize=14)
    plt.grid()
    plt.tight_layout()
    if outfile:
        plt.savefig(outfile, dpi=200)
    plt.close()


def envelope_diagrams(list_of_series, y_label, q_u_list, outfile=None):
    """Multi-penalty panel, matching Figure 5d."""
    colors = ["red", "blue", "green"]
    plt.figure()
    for series_by_impl, color, q_u in zip(list_of_series, colors, q_u_list):
        frame = pd.DataFrame(pool(series_by_impl))
        mean_list, std_list = frame.mean(), frame.std()
        time_steps = np.arange(frame.shape[1])
        plt.plot(time_steps, mean_list, label=f"Mean (q_u={q_u})", color=color)
        plt.fill_between(time_steps, mean_list - std_list, mean_list + std_list,
                         color=color, alpha=0.2,
                         label=f"Standard deviation (q_u={q_u})")
    plt.xlabel("Time steps", size=14)
    plt.ylabel(y_label, size=14)
    plt.legend(fontsize=8)
    plt.grid()
    plt.tight_layout()
    if outfile:
        plt.savefig(outfile, dpi=200)
    plt.close()


def diagnostics(wind_bids, uncertainties, constants):
    """Two checks the previous harness could not make.

    distinct  -- how many of an implementation's N_REPS runs differ. Anything
                 below N_REPS means a fixed internal seed is being reused.
    q_u sens. -- max change in revenue between q_u = 20 and q_u = 140 at a
                 common seed. Zero would mean the implementation ignores the
                 regulator's decision variable.
    """
    print(f"{'implementation':<16}{'distinct/'+str(N_REPS):>12}{'q_u sensitivity':>18}")
    for impl_index, (name, simulate) in enumerate(IMPLEMENTATIONS):
        runs = []
        for rep in range(N_REPS):
            r = call(name, simulate, impl_index, rep,
                     {"wind_bids": list(wind_bids), "q_u": 20},
                     uncertainties, constants)[1]
            runs.append(tuple(np.round(np.asarray(r, dtype=float), 9)))
        lo = np.asarray(call(name, simulate, impl_index, 0,
                             {"wind_bids": list(wind_bids), "q_u": 20},
                             uncertainties, constants)[1], dtype=float)
        hi = np.asarray(call(name, simulate, impl_index, 0,
                             {"wind_bids": list(wind_bids), "q_u": 140},
                             uncertainties, constants)[1], dtype=float)
        flag = "" if len(set(runs)) == N_REPS else "   <-- repeated runs"
        print(f"{name:<16}{len(set(runs)):>12}{np.abs(lo - hi).max():>18.2f}{flag}")


uncertainties = {
    "mu_pi": [45.0, 50.0, 60.0],
    "sigma_pi": [5.0, 5.0, 5.0],
    "mu_ps": 35,
    "sigma_ps": 10,
    "conv_price_params": [(45.0, 5.0), (50.0, 5.0), (60.0, 5.0)],
}

constants = {
    "mu_D": 800,
    "sigma_D": 200,
    "mu_G": 300,
    "sigma_G": 100,
    "a": 0,
    "b": -400,
    "b_conv": [300, 250, 1000],
    "wind_capacity": 1000,
}

WIND_BIDS = [(300, 50)] * 24
Q_U_PANEL_ABC = 0
Q_U_PANEL_D = [20, 80, 140]


if __name__ == "__main__":
    print("=== Diagnostics ===")
    diagnostics(WIND_BIDS, uncertainties, constants)

    # Panels 5a-5c: no intervention by the system regulator.
    prices, revenues, dispatches = run_all(
        Q_U_PANEL_ABC, WIND_BIDS, uncertainties, constants)
    envelope_diagram(prices, "Clearing price (\\$/MWh)",
                     "Figure_5a_market_results_1.png")
    envelope_diagram(dispatches, "Actual dispatched wind energy (MWh)",
                     "Figure_5b_market_results_2.png")
    envelope_diagram(revenues, "Wind-power revenue (\\$)",
                     "Figure_5c_market_results_3.png")

    n = pool(prices).shape[0]
    distinct = len({tuple(np.round(s, 12)) for s in pool(revenues)})
    print(f"\npanels 5a-5c: {n} series, {distinct} distinct")

    # Panel 5d: increasing shortfall penalty.
    by_penalty = []
    for q_u in Q_U_PANEL_D:
        _, rev, _ = run_all(q_u, WIND_BIDS, uncertainties, constants)
        by_penalty.append(rev)
        print(f"q_u = {q_u:>3}: mean daily revenue "
              f"{pool(rev).sum(axis=1).mean():>10.1f}, "
              f"mean hourly sd {pd.DataFrame(pool(rev)).std().mean():>8.1f}")
    envelope_diagrams(by_penalty, "Wind-power revenue (\\$)", Q_U_PANEL_D,
                      "Figure_5d_market_results_4.png")
