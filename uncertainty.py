"""Monte Carlo and Sobol analysis of net export (Section VI-C, Figs. 6-7, Table IX ranges).

Uniform sampling over the Table V ranges, eta_el + eta_h capped at 0.80, and normal
measurement errors on yield and HHV with the centre-point replicate SDs.
"""
import argparse

import numpy as np
import pandas as pd
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

from energy_chain import RESULTS, energy_chain, load_parameters, load_runs

# Replicate standard deviations of the centre point.
# PLACEHOLDERS: the manuscript does not print them. Replace with the measured values
# from the Typha workbook of [8]; Sobol shows they contribute < 0.02 to the variance.
YIELD_SD = 1.3   # percentage points
HHV_SD = 0.25    # MJ/kg

UNCERTAIN = ["eps_HR", "f_loss", "m_dw", "q_evap", "e_HC", "s",
             "eta_el", "eta_h", "u_h", "eta_aux"]


def _apply_cap(p):
    """Cap total CHP efficiency: eta_h <= eta_tot_max - eta_el (manuscript: every draw capped)."""
    p["eta_h"] = np.minimum(p["eta_h"], p["eta_tot_max"] - p["eta_el"])
    return p


def _eval(run, p, dY, dH):
    return energy_chain(run.yield_pct + dY, run.hhv_hc_MJkg + dH, run.h_hc_pct,
                        run.temperature_C, run.loading_pct, p)["e_exp_kWh"]


def monte_carlo(run, ref, rng, n=10_000, seed=0):
    g = np.random.default_rng(seed)
    p = dict(ref)
    for k in UNCERTAIN:
        p[k] = g.uniform(*rng[k], n)
    p = _apply_cap(p)
    return _eval(run, p, g.normal(0, YIELD_SD, n), g.normal(0, HHV_SD, n))


def sobol_indices(run, ref, rng, n=4096, seed=0):
    names = UNCERTAIN + ["yield_error", "hhv_error"]
    bounds = [list(rng[k]) for k in UNCERTAIN] + [[-3 * YIELD_SD, 3 * YIELD_SD], [-3 * HHV_SD, 3 * HHV_SD]]
    problem = {"num_vars": len(names), "names": names, "bounds": bounds,
               "dists": ["unif"] * len(UNCERTAIN) + ["norm", "norm"]}
    # SALib 'norm' bounds are [mean, sd]
    problem["bounds"][-2] = [0, YIELD_SD]
    problem["bounds"][-1] = [0, HHV_SD]
    X = sobol_sample.sample(problem, n, calc_second_order=False, seed=seed)
    p = dict(ref)
    for i, k in enumerate(UNCERTAIN):
        p[k] = X[:, i]
    p = _apply_cap(p)
    y = _eval(run, p, X[:, -2], X[:, -1])
    Si = sobol.analyze(problem, y, calc_second_order=False, seed=seed)
    return pd.DataFrame({"input": names, "ST": Si["ST"], "ST_conf": Si["ST_conf"],
                         "S1": Si["S1"], "S1_conf": Si["S1_conf"]})


def main(n_mc=10_000, n_sobol=4096):
    RESULTS.mkdir(exist_ok=True)
    ref, rng = load_parameters()
    runs = load_runs()
    rows, sob, draws = [], [], {}
    for run in runs.itertuples():
        y = monte_carlo(run, ref, rng, n_mc)
        draws[run.run_id] = y
        ref_val = _eval(run, ref, 0.0, 0.0)
        rows.append(dict(run_id=run.run_id, loading_pct=run.loading_pct,
                         e_exp_reference=round(float(ref_val), 1),
                         e_exp_mean=round(y.mean(), 1), e_exp_p05=round(np.percentile(y, 5), 1),
                         e_exp_p50=round(np.percentile(y, 50), 1), e_exp_p95=round(np.percentile(y, 95), 1),
                         prob_positive=round((y > 0).mean(), 3)))
        s = sobol_indices(run, ref, rng, n_sobol)
        s.insert(0, "run_id", run.run_id)
        sob.append(s)
    mc = pd.DataFrame(rows)
    mc.to_csv(RESULTS / "monte_carlo_net_export.csv", index=False)
    pd.concat(sob).round(4).to_csv(RESULTS / "sobol_total_order.csv", index=False)
    pd.DataFrame(draws).to_csv(RESULTS / "monte_carlo_draws.csv.gz", index=False, compression="gzip")
    print(mc.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=10_000)
    ap.add_argument("--n-sobol", type=int, default=4096)
    a = ap.parse_args()
    main(a.n_mc, a.n_sobol)
