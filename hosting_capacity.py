"""Constrained hosting capacity HC_V,RF on the IEEE 33-bus feeder (Section VII, Tables VI-VII, Figs. 8-9).

HC_V,RF: largest active injection P at a bus such that every bus voltage <= 1.05 pu and
the substation active power >= 0 (no reverse flow); bisection to 2 kW.
CHP = constant P with Q = P tan(arccos pf) in generator convention
(Q > 0 lagging/voltage-raising, Q < 0 leading/absorbing).
Bus numbers in outputs are 1-based (bus 1 = substation), as in the manuscript.
"""
import argparse
import math

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

from energy_chain import RESULTS

V_MAX = 1.05
V_LOW_REPORT = 0.95
TOL_MW = 0.002
P_UPPER_MW = 10.0
PF_MODES = {"pf1": (1.0, 0), "0.9lag": (0.9, +1), "0.95lead": (0.95, -1)}
LOAD_LEVELS = [0.4, 0.6, 0.8, 1.0]
CANDIDATE_BUSES = [6, 18, 33]


class Feeder:
    def __init__(self):
        self.net = pn.case33bw()
        self.net.ext_grid.vm_pu = 1.0
        self.p0 = self.net.load.p_mw.values.copy()
        self.q0 = self.net.load.q_mvar.values.copy()
        self.sg = pp.create_sgen(self.net, bus=0, p_mw=0.0, q_mvar=0.0, name="CHP")

    def solve(self, bus1, P, pf=1.0, sign=0, load=1.0):
        """Run a load flow with P MW at 1-based bus `bus1`. Returns result dict."""
        n = self.net
        n.load.p_mw = self.p0 * load
        n.load.q_mvar = self.q0 * load
        n.sgen.at[self.sg, "bus"] = bus1 - 1
        n.sgen.at[self.sg, "p_mw"] = P
        n.sgen.at[self.sg, "q_mvar"] = sign * P * math.tan(math.acos(pf)) if pf < 1 else 0.0
        pp.runpp(n, algorithm="bfsw", tolerance_mva=1e-10, numba=True)
        vm = n.res_bus.vm_pu.values
        return dict(vmax=vm.max(), vmin=vm.min(), vm=vm.copy(),
                    p_sub=float(n.res_ext_grid.p_mw.iloc[0]),
                    loss_kw=float(n.res_line.pl_mw.sum() * 1000),
                    n_under=int((vm < V_LOW_REPORT).sum()),
                    i_max_ka=float(n.res_line.i_ka.max()))

    def feasible(self, r):
        return r["vmax"] <= V_MAX + 1e-9 and r["p_sub"] >= -1e-9

    def hc(self, bus1, pf, sign, load):
        lo, hi = 0.0, P_UPPER_MW
        while hi - lo > TOL_MW:
            mid = 0.5 * (lo + hi)
            if self.feasible(self.solve(bus1, mid, pf, sign, load)):
                lo = mid
            else:
                hi = mid
        r = self.solve(bus1, hi, pf, sign, load)
        binding = "voltage" if r["vmax"] > V_MAX else "reverse flow"
        return lo, binding

    def loss_neutral(self, bus1, pf, sign, load):
        """Largest P whose losses do not exceed the no-CHP losses at the same load."""
        base = self.solve(bus1, 0.0, pf, sign, load)["loss_kw"]
        f = lambda P: self.solve(bus1, P, pf, sign, load)["loss_kw"]
        a, b = 0.0, P_UPPER_MW          # golden-section search for the loss minimum
        g = (math.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = f(c), f(d)
        while b - a > 0.01:
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a); fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a); fd = f(d)
        lo, hi = 0.5 * (a + b), P_UPPER_MW
        if f(hi) <= base:
            return hi
        while hi - lo > TOL_MW:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) <= base else (lo, mid)
        return lo


def main(all_buses=True):
    RESULTS.mkdir(exist_ok=True)
    fd = Feeder()

    base = fd.solve(1, 0.0)
    pd.DataFrame([dict(load_level=1.0, losses_kW=round(base["loss_kw"], 2), vmin_pu=round(base["vmin"], 4),
                       vmin_bus=int(np.argmin(base["vm"]) + 1), buses_below_0p95=base["n_under"])]) \
        .to_csv(RESULTS / "feeder_base_case.csv", index=False)

    buses = range(2, 34) if all_buses else CANDIDATE_BUSES
    rows = []
    for load in LOAD_LEVELS:
        for bus in buses:
            for mode, (pf, sign) in PF_MODES.items():
                hc, binding = fd.hc(bus, pf, sign, load)
                rows.append(dict(bus=bus, load_pct=int(load * 100), mode=mode,
                                 HC_VRF_MW=round(hc, 3), binding=binding))
        print(f"HC done at load {load:.0%}")
    hc = pd.DataFrame(rows)
    hc.to_csv(RESULTS / "hosting_capacity_all_buses.csv", index=False)

    ln = []
    for load in LOAD_LEVELS:
        for bus in CANDIDATE_BUSES:
            ln.append(dict(bus=bus, load_pct=int(load * 100),
                           loss_neutral_MW_pf1=round(fd.loss_neutral(bus, 1.0, 0, load), 3)))
    ln = pd.DataFrame(ln)
    ln.to_csv(RESULTS / "loss_neutral_capacity.csv", index=False)

    # Table VI (peak load, candidate buses)
    pk = hc[(hc.load_pct == 100) & hc.bus.isin(CANDIDATE_BUSES)]
    t6 = pk.pivot(index="bus", columns="mode", values="HC_VRF_MW")[["pf1", "0.9lag", "0.95lead"]]
    t6["binding_pf1"] = pk[pk["mode"] == "pf1"].set_index("bus").binding
    t6["loss_neutral_MW"] = ln[ln.load_pct == 100].set_index("bus").loss_neutral_MW_pf1
    t6.reset_index().to_csv(RESULTS / "table6_candidate_buses_peak.csv", index=False)

    # Table VII (candidate buses, all load levels)
    t7 = hc[hc.bus.isin(CANDIDATE_BUSES)].pivot_table(index=["bus", "load_pct"], columns="mode",
                                                      values="HC_VRF_MW")[["pf1", "0.9lag", "0.95lead"]]
    t7.reset_index().to_csv(RESULTS / "table7_hc_by_load_and_pf.csv", index=False)

    # Fig. 9a: voltage along main feeder (buses 1-18) without CHP and with injections at bus 18
    prof = {"bus": list(range(1, 19))}
    for P in [0.0, 0.73, float(t6.loc[18, "pf1"])]:
        prof[f"V_pu_P{P:.2f}MW"] = fd.solve(18, P)["vm"][:18].round(5)
    pd.DataFrame(prof).to_csv(RESULTS / "fig9a_voltage_profile_bus18.csv", index=False)

    # Fig. 9b: losses vs injection at candidate buses (unity and 0.9 lagging), peak load
    lc = []
    for bus in CANDIDATE_BUSES:
        for mode in ["pf1", "0.9lag"]:
            pf, sign = PF_MODES[mode]
            for P in np.round(np.arange(0, 5.01, 0.05), 2):
                lc.append(dict(bus=bus, mode=mode, P_MW=P, losses_kW=round(fd.solve(bus, P, pf, sign)["loss_kw"], 3)))
    pd.DataFrame(lc).to_csv(RESULTS / "fig9b_losses_vs_injection.csv", index=False)

    # Reference plant (0.73 MW) effect at bus 18
    eff = []
    for load in [0.4, 1.0]:
        for P in [0.0, 0.73]:
            r = fd.solve(18, P, load=load)
            eff.append(dict(load_pct=int(load * 100), P_MW_bus18=P, losses_kW=round(r["loss_kw"], 1),
                            buses_below_0p95=r["n_under"], vmin_pu=round(r["vmin"], 4)))
    pd.DataFrame(eff).to_csv(RESULTS / "reference_plant_bus18_effect.csv", index=False)

    print(t6.to_string())
    print(t7.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates-only", action="store_true", help="skip the all-bus sweep (Fig. 8b)")
    main(all_buses=not ap.parse_args().candidates_only)
