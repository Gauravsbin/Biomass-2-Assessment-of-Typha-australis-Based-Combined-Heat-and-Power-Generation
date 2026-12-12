"""Process-to-grid decision framework (Section VII-D, Eq. 8, Tables VIII-IX).

Needs results/ from energy_chain.py, uncertainty.py and hosting_capacity.py.
"""
import numpy as np
import pandas as pd

from energy_chain import RESULTS, load_parameters, p_pcc_MW

BEST_RUN = "B4A-08"
L_MIN = 40
PLANT_SIZES = [10_000, 20_000, 40_000]


def max_throughput(hc_MW, e_exp, supply, tau_op):
    """Eq. (8): largest feasible dry feed (t/yr)."""
    return np.minimum(supply, 1000.0 * tau_op * hc_MW / e_exp)


def main():
    p, _ = load_parameters()
    hc = pd.read_csv(RESULTS / "hosting_capacity_all_buses.csv")
    ln = pd.read_csv(RESULTS / "loss_neutral_capacity.csv")
    mc = pd.read_csv(RESULTS / "monte_carlo_net_export.csv").set_index("run_id")
    draws = pd.read_csv(RESULTS / "monte_carlo_draws.csv.gz")

    e_ref = mc.loc[BEST_RUN, "e_exp_reference"]
    e_p95 = mc.loc[BEST_RUN, "e_exp_p95"]

    # Peak-load summary across all buses (Fig. 8b text)
    pk = hc[hc.load_pct == 100]
    summ = pk.groupby("mode").HC_VRF_MW.agg(["min", "median", "max"])
    summ["bus_min"] = pk.loc[pk.groupby("mode").HC_VRF_MW.idxmin()].set_index("mode").bus
    summ["bus_max"] = pk.loc[pk.groupby("mode").HC_VRF_MW.idxmax()].set_index("mode").bus
    summ.round(3).to_csv(RESULTS / "hc_peak_summary_all_buses.csv")

    # Table VIII
    cases = [(6, "pf1"), (18, "pf1"), (18, "0.9lag"), (18, "0.95lead"), (33, "pf1")]
    rows = []
    for bus, mode in cases:
        h = hc[(hc.bus == bus) & (hc["mode"] == mode) & (hc.load_pct == L_MIN)].HC_VRF_MW.iloc[0]
        export_gwh = h * p["tau_op"] / 1000.0
        rows.append(dict(bus=bus, mode=mode, HC_MW=round(h, 2),
                         max_feed_kt=round(max_throughput(h, e_ref, p["S"], p["tau_op"]) / 1000, 1),
                         robust_feed_kt=round(max_throughput(h, e_p95, p["S"], p["tau_op"]) / 1000, 1),
                         export_GWh=round(export_gwh, 1),
                         avoided_co2_kt=round(export_gwh * p["EF"] / 1000, 2),
                         share_of_regional_supply_pct=round(100 * max_throughput(h, e_ref, p["S"], p["tau_op"]) / p["S"], 1)))
    pd.DataFrame(rows).to_csv(RESULTS / "table8_max_throughput_40pct_load.csv", index=False)

    # Same-energy comparison B4A-03 vs B4A-08 at bus 18, pf 1
    h18 = hc[(hc.bus == 18) & (hc["mode"] == "pf1") & (hc.load_pct == L_MIN)].HC_VRF_MW.iloc[0]
    cmp_ = pd.DataFrame([dict(run_id=r, e_exp_ref=mc.loc[r, "e_exp_reference"],
                              feed_t_per_yr=round(max_throughput(h18, mc.loc[r, "e_exp_reference"], p["S"], p["tau_op"]), -2),
                              prob_positive=mc.loc[r, "prob_positive"]) for r in mc.index if mc.loc[r, "e_exp_reference"] > 0])
    cmp_.to_csv(RESULTS / "condition_comparison_bus18.csv", index=False)

    # Table IX
    def limit(bus, load):
        h = hc[(hc.bus == bus) & (hc.load_pct == load)].set_index("mode").HC_VRF_MW
        l = ln[(ln.bus == bus) & (ln.load_pct == load)].loss_neutral_MW_pf1.iloc[0]
        return min(h["pf1"], h["0.9lag"], l)

    rows = []
    for m in PLANT_SIZES:
        P = p_pcc_MW(draws[BEST_RUN].values, m, p["tau_op"])
        P_ref = float(p_pcc_MW(e_ref, m, p["tau_op"]))
        rows.append(dict(dry_feed_t_per_yr=m, P_PCC_MW=round(P_ref, 2),
                         P_p05_MW=round(np.percentile(P, 5), 2), P_p95_MW=round(np.percentile(P, 95), 2),
                         fits_all_limits_peak=", ".join(str(b) for b in [6, 18, 33] if P_ref <= limit(b, 100)),
                         fits_all_limits_40pct=", ".join(str(b) for b in [6, 18, 33] if P_ref <= limit(b, 40))))
    pd.DataFrame(rows).to_csv(RESULTS / "table9_plant_sizes.csv", index=False)

    print(summ.round(2).to_string())
    print(pd.DataFrame(rows).to_string(index=False))
    print(cmp_.to_string(index=False))


if __name__ == "__main__":
    main()
