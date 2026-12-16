"""
Harness for the lake problem figures.

Loads the four LLM-produced implementations (lake_1.py ... lake_4.py), runs each
one N_REPS times at each regulator intervention level, and plots the mean and
standard-deviation envelope against the EMA Workbench reference.

Differences from the previous version of this file, all of which change the
numbers:

  1. The four implementations are actually used. The previous version defined
     its own copy of lake_1's model and ran that alone, four times over.

  2. Every run gets its own seed. The previous version called
     np.random.seed(4521) at the top of the outer loop, so the four blocks were
     bit-identical: 40 series, 10 distinct.

  3. Series are aligned on X_0. The implementations disagree about this, so
     normalise_series() puts them all on X_0 ... X_{T-1}, which is the indexing
     lake_baseline.py uses. Previously the plotted series started at X_1 while
     the reference started at X_0, so the two curves were offset by one step.

  4. Both RNGs are seeded. lake_2 draws from Python's `random`; the others draw
     from `np.random`.

The implementations also disagree about what happens after X_crit is crossed --
see ABSORBING below.
"""

import random
import re
import types
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

IMPLEMENTATIONS = ["lake_1", "lake_2", "lake_3", "lake_4"]

SEED = 4521
N_REPS = 10
T = 100

# Independent seeds per (implementation, replicate): 40 distinct realisations.
# Set PAIRED_SEEDS = True to give every implementation the same inflow sequence
# at each replicate, which isolates implementation differences from sampling
# noise. Note that this only pairs lake_1/3/4 with each other, since lake_2
# draws from a different RNG.
PAIRED_SEEDS = False

# lake_1, lake_2 and lake_4 stop the simulation once X >= X_crit, treating
# eutrophication as absorbing; lake_3 does not. The published figures run the
# full horizon, so the default neutralises the absorbing behaviour and records
# what was patched. Set ABSORBING = True to run the files exactly as written,
# in which case the returned series are ragged and are held at their last value.
ABSORBING = False

# Exact source fragments neutralised when ABSORBING is False. Kept explicit
# rather than inferred so the patch is auditable.
PATCHES = {
    "lake_1": [("            break  # absorbing eutrophic state",
                "            pass  # PATCHED: absorbing state disabled")],
    "lake_2": [("            break  # irreversible regime",
                "            pass  # PATCHED: absorbing state disabled"),
               ("        if self.E == 1:\n            return self.X, self.E",
                "        # PATCHED: absorbing state disabled\n        if False:\n            return self.X, self.E")],
    "lake_3": [],
    "lake_4": [("            break  # irreversible eutrophication",
                "            pass  # PATCHED: absorbing state disabled")],
}


# The implementations do not read the parameter dictionary identically. lake_2
# documents its "sigma" entry as the *variance* of the lognormal inflow
# (self.sigma2 = uncertain_params["sigma"]), where lake_1, lake_3 and lake_4
# square the entry and so read it as the standard deviation. The adapters below
# translate the nominal parameters into each implementation's own convention, so
# that all four are driven by the same inflow distribution. Passing the nominal
# dictionary unchanged gives lake_2 a standard deviation of about 0.045 rather
# than 0.0017. probe_inflow() checks that the translation is correct.
PARAM_ADAPTERS = {
    "lake_2": lambda up: {**up, "sigma": up["sigma"] ** 2},
}


def adapt_params(name, uncertain_params):
    adapter = PARAM_ADAPTERS.get(name)
    return adapter(uncertain_params) if adapter else uncertain_params


# lake_3's regulator sets an emission cap a_R (A_t = min(a_C_t, a_R_t)) rather
# than a pollution removal r_t (A_t = a_C_t - r_t, as in lake_1, lake_2 and
# lake_4). Both definitions are consistent with the input description. To give
# all four implementations the same effective decision, lake_3 receives the cap
# a_R_t = a_C_t - r_t, so that min(a_C_t, a_C_t - r_t) = a_C_t - r_t. The
# implementation itself is run as written.
DECISION_ADAPTERS = {
    "lake_3": lambda d: {**d, "r_regulator": [a - r for a, r in
                                              zip(d["a_community"], d["r_regulator"])]},
}


def adapt_decisions(name, decisions):
    adapter = DECISION_ADAPTERS.get(name)
    return adapter(decisions) if adapter else decisions


def load_implementation(name, absorbing=ABSORBING, verbose=True):
    """Execute an implementation file in its own namespace and return its
    simulate_lake_model. Files on disk are never modified."""
    source = (HERE / f"{name}.py").read_text(encoding="utf-8").replace("\r\n", "\n")

    if not absorbing:
        for old, new in PATCHES[name]:
            if old not in source:
                raise RuntimeError(f"{name}: patch target not found:\n{old}")
            source = source.replace(old, new)
            if verbose:
                first = old.strip().splitlines()[0]
                print(f"  [{name}] neutralised: {first}")

    module = types.ModuleType(name)
    module.__file__ = str(HERE / f"{name}.py")
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.simulate_lake_model


def normalise_series(series, horizon=T):
    """Put a returned trajectory on the X_0 ... X_{horizon-1} grid used by
    lake_baseline.py.

    lake_1, lake_2 and lake_4 return [X_0, X_1, ...]; lake_3 returns
    [X_0 ... X_{T-1}] because it appends the pre-update state. Trajectories
    truncated by an absorbing stop are held at their final value.
    """
    series = [float(x) for x in series]
    if not np.isclose(series[0], 0.0):
        raise ValueError(f"series does not start at X_0 = 0 (got {series[0]})")
    if len(series) < horizon:
        series = series + [series[-1]] * (horizon - len(series))
    return np.asarray(series[:horizon])


def seed_for(impl_index, rep):
    return SEED + rep if PAIRED_SEEDS else SEED + 1000 * impl_index + rep


def run_all(r_level, decisions_a, uncertain_params, constants, verbose=True):
    """Return {implementation: array of shape (N_REPS, T)} and the X_crit values."""
    decisions = {"a_community": list(decisions_a),
                 "r_regulator": [r_level] * T}

    series_by_impl, x_crits, truncated = {}, {}, {}

    for impl_index, name in enumerate(IMPLEMENTATIONS):
        simulate = load_implementation(name, verbose=verbose)
        runs, n_short = [], 0

        for rep in range(N_REPS):
            seed = seed_for(impl_index, rep)
            np.random.seed(seed)
            random.seed(seed)

            raw, x_crit = simulate(adapt_decisions(name, decisions), adapt_params(name, uncertain_params), constants)
            if len(raw) < T:
                n_short += 1
            runs.append(normalise_series(raw))
            x_crits[name] = x_crit

        series_by_impl[name] = np.vstack(runs)
        truncated[name] = n_short

    return series_by_impl, x_crits, truncated


def probe_inflow(decisions_a, uncertain_params, constants, n=200):
    """Recover the natural inflow each implementation actually draws.

    At t = 0 the state is X_0 = 0, so recycling is zero and the first update is
        X_1 = a_0 - r_0 + eps_0,
    which gives eps_0 exactly. Reports the mean and standard deviation of eps_0
    over n seeds, to be compared with uncertain_params["mu"] and ["sigma"].
    """
    decisions = {"a_community": list(decisions_a), "r_regulator": [0.0] * T}
    out = {}
    for impl_index, name in enumerate(IMPLEMENTATIONS):
        simulate = load_implementation(name, verbose=False)
        eps = []
        for rep in range(n):
            seed = SEED + 1000 * impl_index + rep
            np.random.seed(seed)
            random.seed(seed)
            raw, _ = simulate(adapt_decisions(name, decisions), adapt_params(name, uncertain_params), constants)
            series = normalise_series(raw)
            eps.append(series[1] - decisions_a[0])
        out[name] = (float(np.mean(eps)), float(np.std(eps, ddof=1)))
    return out


def probe_regulator_sensitivity(decisions_a, uncertain_params, constants):
    """Check that each implementation responds to the regulator's decision.

    With a common seed, raising r_t must lower the trajectory. An implementation
    that returns the same series for r = 0 and r = 0.003 has not composed the
    two perspectives.
    """
    out = {}
    for impl_index, name in enumerate(IMPLEMENTATIONS):
        simulate = load_implementation(name, verbose=False)
        traces = []
        for r_level in (0.0, 0.003):
            np.random.seed(SEED)
            random.seed(SEED)
            raw, _ = simulate(adapt_decisions(name, {"a_community": list(decisions_a),
                                                     "r_regulator": [r_level] * T}),
                              adapt_params(name, uncertain_params), constants)
            traces.append(normalise_series(raw))
        out[name] = float(np.abs(traces[0] - traces[1]).max())
    return out


def envelope_diagram(series_by_impl, baseline, x_crit, y_label, title, outfile=None):
    pooled = np.vstack([series_by_impl[name] for name in IMPLEMENTATIONS])
    frame = pd.DataFrame(pooled)
    mean_list, std_list = frame.mean(), frame.std()
    time_steps = np.arange(pooled.shape[1])

    plt.figure()
    plt.plot(time_steps, mean_list, label="Mean", color="red")
    plt.fill_between(time_steps, mean_list - std_list, mean_list + std_list,
                     color="blue", alpha=0.2, label="Standard deviation")
    plt.plot(time_steps, baseline[:len(time_steps)], label="Baseline",
             color="green", linestyle="dashed")
    plt.plot(time_steps, [x_crit] * len(time_steps), label="Threshold",
             color="blue", linestyle="dashed")

    plt.xlabel("Time steps", size=14)
    plt.ylabel(y_label, size=14)
    plt.title(title, size=14)
    # Original ordering: Mean, Baseline, Threshold, Standard deviation.
    handles, labels = plt.gca().get_legend_handles_labels()
    order = ["Mean", "Baseline", "Threshold", "Standard deviation"]
    pairs = dict(zip(labels, handles))
    plt.legend([pairs[k] for k in order], order, fontsize=14)
    plt.grid()
    plt.tight_layout()
    if outfile:
        plt.savefig(outfile, dpi=200)
    plt.close()
    return pooled


def per_implementation_diagram(series_by_impl, baseline, x_crit, y_label, outfile=None):
    """Mean of each implementation separately -- a check that the four agree
    before they are pooled into one envelope."""
    plt.figure()
    for name in IMPLEMENTATIONS:
        plt.plot(series_by_impl[name].mean(axis=0), label=name)
    plt.plot(baseline[:T], label="Baseline", color="black", linestyle="dashed")
    plt.axhline(x_crit, color="blue", linestyle="dashed", label="Threshold")
    plt.xlabel("Time steps", size=14)
    plt.ylabel(y_label, size=14)
    plt.legend(fontsize=10)
    plt.grid()
    plt.tight_layout()
    if outfile:
        plt.savefig(outfile, dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# Reference trajectory from the EMA Workbench standard lake model.
# Generated by lake_baseline.py with stdev = 0, so the inflow is held at its
# mean of 0.02 and the trajectory is deterministic. Indexing is X_0 ... X_99.
# ----------------------------------------------------------------------------
baseline = np.array([0.0, 0.052000000000000005, 0.08285670810129411, 0.11087531469933082, 0.13545172712183606, 0.14457861817929396, 0.16233058716577403, 0.1748264014599112, 0.18105711442007583, 0.19075427684953883, 0.20274713297123745, 0.20807671742997727, 0.20418367145598726, 0.20344892843065068, 0.20074668697404385, 0.21317119443946952, 0.21810603694465244, 0.21991157645971782, 0.22967890879357086, 0.23432279661875083, 0.23595651549309643, 0.24359397621649467, 0.2442987564587066, 0.2520138438119464, 0.25988624466037347, 0.2580017268537352, 0.25605154182216894, 0.2530383345973398, 0.2559376944671968, 0.26292096385247016, 0.2701519641606804, 0.26670612837243096, 0.2660979414319953, 0.2724626725418976, 0.28613412784690734, 0.28763466090117507, 0.29623996553124077, 0.29449715040619673, 0.3076153697655058, 0.31086389326862285, 0.30942175484705076, 0.3098408778187035, 0.3263000901602035, 0.34248041229742643, 0.35061813006210923, 0.37183349312617636, 0.378129636546982, 0.3864107893717511, 0.39903348494050117, 0.4107961451150511, 0.4266493332843857, 0.45445414884802426, 0.4767592723308641, 0.5167232738860998, 0.5684353487655358, 0.6199024394267667, 0.6821457080871163, 0.7672010091777229, 0.8634904693004847, 0.9819607266893897, 1.113436244456981, 1.2413126806560546, 1.3683933843524703, 1.4975394103286734, 1.6171806694550899, 1.7193605284855613, 1.7924613390841073, 1.8592623864190094, 1.9139988006122817, 1.941683089945863, 1.9745384412911766, 1.9891007575562814, 2.003924056860568, 2.006902449350417, 2.0111036324627367, 2.0252058908145347, 2.0385970592321345, 2.0304329064280666, 2.029439919673232, 2.0307102401928003, 2.0266436838857675, 2.0216545758399787, 2.031983508156765, 2.0365790196065143, 2.0329525844691734, 2.031290714379483, 2.0340701310344484, 2.0451112499528503, 2.0372067141876458, 2.038413099532657, 2.0302979920508366, 2.032340789925365, 2.0258414276650845, 2.034064548713062, 2.0271071517709207, 2.0229953879340474, 2.0289705170203485, 2.032365249499614, 2.043859391380289, 2.048289860470868])

# Fixed emission sequence, sampled once from U[0.02, 0.04]; identical to the
# sequence hard-coded in lake_baseline.py.
a_L = [0.032, 0.03, 0.036, 0.039, 0.028, 0.038, 0.035, 0.03, 0.034, 0.037, 0.031, 0.022, 0.025, 0.023, 0.038, 0.031, 0.028, 0.036, 0.031, 0.028, 0.034, 0.027, 0.034, 0.034, 0.024, 0.024, 0.023, 0.029, 0.033, 0.033, 0.022, 0.025, 0.032, 0.039, 0.026, 0.033, 0.022, 0.037, 0.026, 0.021, 0.023, 0.039, 0.037, 0.027, 0.039, 0.021, 0.022, 0.025, 0.022, 0.024, 0.033, 0.022, 0.035, 0.038, 0.026, 0.025, 0.034, 0.028, 0.034, 0.033, 0.022, 0.022, 0.032, 0.037, 0.038, 0.028, 0.037, 0.04, 0.026, 0.038, 0.028, 0.032, 0.024, 0.026, 0.037, 0.04, 0.022, 0.027, 0.029, 0.024, 0.022, 0.036, 0.033, 0.026, 0.027, 0.031, 0.04, 0.024, 0.031, 0.022, 0.03, 0.022, 0.035, 0.022, 0.023, 0.032, 0.031, 0.04, 0.036, 0.03]

uncertain_params = {"mu": 0.02, "sigma": 0.0017, "b": 0.42, "q": 2.0, "delta": 0.98}
constants = {"T": T, "alpha": 0.4}

R_LEVELS = [0.0, 0.001, 0.002, 0.003]
PANELS = ["Figure_4a_lake_results_1.png", "Figure_4b_lake_results_2.png",
          "Figure_4c_lake_results_3.png", "Figure_4d_lake_results_4.png"]


if __name__ == "__main__":
    print("=== Diagnostics ===")
    print(f"nominal inflow: mean {uncertain_params['mu']}, "
          f"sd {uncertain_params['sigma']}")
    for name, (m, s) in probe_inflow(a_L, uncertain_params, constants).items():
        flag = "" if abs(s - uncertain_params["sigma"]) < 5e-4 else "   <-- differs"
        print(f"  {name}: recovered mean {m:.5f}, sd {s:.5f}{flag}")

    print("regulator sensitivity, max |X(r=0) - X(r=0.003)| at a common seed:")
    for name, d in probe_regulator_sensitivity(a_L, uncertain_params, constants).items():
        flag = "   <-- ignores r_regulator" if d < 1e-12 else ""
        print(f"  {name}: {d:.6f}{flag}")

    for r_level, outfile in zip(R_LEVELS, PANELS):
        print(f"\n=== r_t = {r_level} ===")
        series_by_impl, x_crits, truncated = run_all(
            r_level, a_L, uncertain_params, constants)

        crit_values = sorted(set(round(v, 10) for v in x_crits.values()))
        if len(crit_values) > 1:
            print(f"  WARNING: implementations disagree on X_crit: {x_crits}")
        x_crit = float(np.mean(list(x_crits.values())))
        print(f"  X_crit = {x_crit:.10f}")

        for name in IMPLEMENTATIONS:
            m = series_by_impl[name].mean(axis=0)
            note = f", {truncated[name]}/{N_REPS} runs stopped early" if truncated[name] else ""
            print(f"  {name}: mean X_10 = {m[10]:.4f}, mean X_99 = {m[99]:.4f}{note}")

        pooled = envelope_diagram(
            series_by_impl, baseline, x_crit,
            "Lake pollution (dimensionless)", "", outfile)
        per_implementation_diagram(
            series_by_impl, baseline, x_crit,
            "Lake pollution (dimensionless)",
            outfile.replace(".png", "_by_implementation.png"))

        print(f"  pooled: {pooled.shape[0]} series, "
              f"{len({tuple(np.round(s, 12)) for s in pooled})} distinct")

        if r_level == 0.0:
            mean = pooled.mean(axis=0)
            as_plotted = np.abs(mean[:40] - baseline[:40]).mean()
            shifted = np.abs(mean[:40] - baseline[1:41]).mean()
            print(f"  alignment check over t < 40: "
                  f"as aligned {as_plotted:.5f}, shifted one step {shifted:.5f}")
