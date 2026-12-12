"""HTC mass/energy balance and hydrochar CHP model (manuscript Sections V-VI, Eqs. 1-7).

All quantities are per tonne of dry Typha feed unless stated otherwise.
Functions are vectorised: any argument may be a NumPy array (used by the Monte Carlo).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_parameters(path=DATA / "plant_parameters.csv"):
    """Return {symbol: reference}, {symbol: (low, high)} from plant_parameters.csv (Table V)."""
    df = pd.read_csv(path)
    ref = dict(zip(df.symbol, df.reference))
    rng = {r.symbol: (r.low, r.high) for r in df.itertuples() if r.low != r.high}
    return ref, rng


def load_runs(path=DATA / "typha_runs.csv"):
    return pd.read_csv(path)


def energy_chain(yield_pct, hhv_hc, h_hc_pct, T, loading_pct, p):
    """Evaluate Eqs. (1)-(6) for one or many runs.

    yield_pct   : hydrochar mass yield Y (% of dry feed)
    hhv_hc      : hydrochar HHV (MJ/kg, dry)
    h_hc_pct    : hydrochar hydrogen (wt %, dry) for the LHV correction
    T           : HTC temperature (deg C)
    loading_pct : biomass-to-water loading (%); w = 100 / loading
    p           : parameter dict (symbols of plant_parameters.csv)
    """
    Y = np.asarray(yield_pct, float)
    hhv = np.asarray(hhv_hc, float)
    w = 100.0 / np.asarray(loading_pct, float)          # kg water per kg dry feed
    M_hc = 10.0 * Y                                      # kg hydrochar per t dry feed
    E_ret = Y * hhv / 100.0                              # MJ per kg dry feed, Eq. (1)
    eta_E = E_ret / p["HHV_F"]                           # energy yield, Eq. (1)
    lhv = hhv - 2.442 * 8.936 * np.asarray(h_hc_pct, float) / 100.0
    E_fuel = M_hc * lhv                                  # MJ per t dry feed

    # Eq. (2): HTC heat, MJ/t dry feed (kJ/kg == MJ/t)
    q_htc = (w * p["cp_w"] + p["cp_b"]) * (np.asarray(T, float) - p["T0"]) \
        * (1 - p["eps_HR"]) / (1 - p["f_loss"])
    # Eq. (3): drying heat, MJ/t dry feed
    q_dry = M_hc * (p["m_dw"] / (1 - p["m_dw"]) - p["m_f"] / (1 - p["m_f"])) * p["q_evap"]
    # Eq. (4): HTC electricity, kWh/t dry feed
    e_htc = M_hc / 1000.0 * p["e_HC"] * ((1 - p["s"]) + p["s"] * (1 + w) / (1 + p["w_ref"]))

    # Eq. (5): hydrochar fuel energy diverted to auxiliary boiler (MJ/t)
    chp_heat_usable = p["u_h"] * p["eta_h"] * E_fuel
    x = np.maximum(0.0, (q_htc + q_dry - chp_heat_usable) / (p["eta_aux"] - p["u_h"] * p["eta_h"]))
    x = np.minimum(x, E_fuel)                            # cannot burn more than produced
    # Eq. (6): net electricity export at the connection point (kWh/t)
    e_exp = p["eta_el"] * (E_fuel - x) / 3.6 - e_htc
    avoided_co2 = e_exp * p["EF"] / 1000.0               # kg CO2 per t dry feed

    return dict(hydrochar_kg=M_hc, E_ret_MJkg=E_ret, energy_yield=eta_E,
                lhv_hc_MJkg=lhv, E_fuel_MJ=E_fuel, q_htc_MJ=q_htc, q_dry_MJ=q_dry,
                e_htc_kWh=e_htc, x_aux_MJ=x, e_exp_kWh=e_exp, avoided_co2_kg=avoided_co2)


def p_pcc_MW(e_exp_kWh_per_t, feed_t_per_yr, tau_op):
    """Eq. (7): power at the point of common coupling (MW)."""
    return np.asarray(e_exp_kWh_per_t) * feed_t_per_yr / (1000.0 * tau_op)


def run_all_runs(runs=None, p=None):
    """Per-run energy balance at reference parameters (Table IV, Fig. 5/6 data)."""
    if p is None:
        p, _ = load_parameters()
    runs = load_runs() if runs is None else runs
    out = energy_chain(runs.yield_pct, runs.hhv_hc_MJkg, runs.h_hc_pct,
                       runs.temperature_C, runs.loading_pct, p)
    df = runs[["run_id", "temperature_C", "time_h", "loading_pct", "yield_pct", "hhv_hc_MJkg"]].copy()
    for k, v in out.items():
        df[k] = np.round(v, 4)
    return df


def main():
    RESULTS.mkdir(exist_ok=True)
    df = run_all_runs()
    df.to_csv(RESULTS / "energy_balance_per_run.csv", index=False)

    # Table IV layout (GJ for heat/fuel, kWh for electricity)
    t4 = pd.DataFrame({
        "run_id": df.run_id,
        "condition": [f"{t:g} C, {h:g} h, {l:g} %" for t, h, l in zip(df.temperature_C, df.time_h, df.loading_pct)],
        "hydrochar_kg": df.hydrochar_kg.round(0),
        "hhv_MJkg": df.hhv_hc_MJkg,
        "E_ret_MJkg": df.E_ret_MJkg.round(2),
        "fuel_energy_LHV_GJ": (df.E_fuel_MJ / 1000).round(1),
        "q_htc_GJ": (df.q_htc_MJ / 1000).round(2),
        "q_dry_GJ": (df.q_dry_MJ / 1000).round(2),
        "aux_boiler_fuel_GJ": (df.x_aux_MJ / 1000).round(2),
        "e_htc_kWh": df.e_htc_kWh.round(0),
        "net_export_kWh": df.e_exp_kWh.round(0),
        "avoided_co2_kg": df.avoided_co2_kg.round(0),
    })
    t4.to_csv(RESULTS / "table4_mass_energy_balance.csv", index=False)

    # Net export by loading (medians; meaningful once all 28 runs are in typha_runs.csv)
    df.groupby("loading_pct").e_exp_kWh.agg(["median", "count"]).round(0) \
        .rename(columns={"median": "median_net_export_kWh", "count": "n_runs"}) \
        .to_csv(RESULTS / "net_export_by_loading.csv")
    print(t4.to_string(index=False))


if __name__ == "__main__":
    main()
