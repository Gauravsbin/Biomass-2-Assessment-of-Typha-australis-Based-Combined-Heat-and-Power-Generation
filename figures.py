"""Figures 5-9 of the results section, drawn from the CSVs in results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from energy_chain import RESULTS, ROOT

FIG = ROOT / "figures"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # fixed categorical order
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be"]  # loading 1 -> 10 %
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "axes.axisbelow": True, "savefig.dpi": 300})
COL = 3.5  # IEEE single-column width (in)


def fig5():
    d = pd.read_csv(RESULTS / "energy_balance_per_run.csv")
    items = [("E_fuel_MJ", "Hydrochar fuel (LHV)"), ("q_htc_MJ", "HTC heat"), ("q_dry_MJ", "Drying heat"),
             ("x_aux_MJ", "Fuel to aux. boiler"), ("e_exp_kWh", "Net export")]
    x = np.arange(len(d))
    w = 0.16
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    cols = C + ["#ee7fac"]
    for i, (k, lab) in enumerate(items):
        v = d[k] * (3.6 if k == "e_exp_kWh" else 1) / 1000  # GJ
        ax.bar(x + (i - 2) * w, v, w * 0.9, color=cols[i], label=lab)
    ax.set_xticks(x, d.run_id)
    ax.set_ylabel("Energy per tonne dry feed (GJ)")
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig5_energy_flows.png"); plt.close(fig)


def fig6():
    mc = pd.read_csv(RESULTS / "monte_carlo_net_export.csv").sort_values("e_exp_reference")
    loads = sorted(mc.loading_pct.unique())
    cmap = {l: SEQ[min(int(i * (len(SEQ) - 1) / max(len(loads) - 1, 1)), len(SEQ) - 1)] for i, l in enumerate(loads)}
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    y = np.arange(len(mc))
    for yi, r in zip(y, mc.itertuples()):
        ax.plot([r.e_exp_p05, r.e_exp_p95], [yi, yi], color="#9c9c9c", lw=2, solid_capstyle="round")
        ax.scatter(r.e_exp_reference, yi, s=36, color=cmap[r.loading_pct], edgecolor="#1b64be", lw=0.6, zorder=3)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_yticks(y, mc.run_id)
    ax.set_xlabel("Net export (kWh per t dry feed)")
    for l in loads:
        ax.scatter([], [], color=cmap[l], edgecolor="#1b64be", lw=0.6, label=f"{l:g} % loading")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig6_net_export_mc.png"); plt.close(fig)


def fig7():
    s = pd.read_csv(RESULTS / "sobol_total_order.csv")
    t = s.pivot(index="input", columns="run_id", values="ST")
    t = t[(t >= 0.03).any(axis=1)].sort_values(t.columns[-1])
    runs = [r for r in ["B4A-08", "B4A-03", "B4A-21"] if r in t.columns] or list(t.columns)
    y = np.arange(len(t)); h = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for i, r in enumerate(runs):
        ax.barh(y + (i - (len(runs) - 1) / 2) * h, t[r], h * 0.9, color=C[i], label=r)
    ax.set_yticks(y, t.index)
    ax.set_xlabel("Total-order Sobol index")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig7_sobol.png"); plt.close(fig)


def fig8b():
    hc = pd.read_csv(RESULTS / "hosting_capacity_all_buses.csv")
    pk = hc[hc.load_pct == 100]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for i, (mode, lab) in enumerate([("pf1", "Unity pf"), ("0.9lag", "0.9 lagging")]):
        d = pk[pk["mode"] == mode].sort_values("bus")
        ax.plot(d.bus, d.HC_VRF_MW, color=C[i], lw=2, label=lab)
        v = d[d.binding == "voltage"]
        ax.scatter(v.bus, v.HC_VRF_MW, marker="^", s=22, color=C[i], edgecolor="white", lw=0.8, zorder=3)
    ax.set_xlabel("Bus"); ax.set_ylabel("HC$_{V,RF}$ at peak load (MW)")
    ax.set_xticks(range(2, 34, 2))
    ax.legend(frameon=False, fontsize=6.5, title="▲ voltage binds", title_fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / "fig8b_hc_per_bus.png"); plt.close(fig)


def fig9():
    v = pd.read_csv(RESULTS / "fig9a_voltage_profile_bus18.csv")
    l = pd.read_csv(RESULTS / "fig9b_losses_vs_injection.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 4.2))
    for i, c in enumerate([c for c in v.columns if c.startswith("V_pu")]):
        P = c.split("P")[1].replace("MW", "")
        a.plot(v.bus, v[c], color=C[i], lw=2, label="No CHP" if float(P) == 0 else f"{P} MW at bus 18")
    for y in (0.95, 1.05):
        a.axhline(y, ls=":", color="#555", lw=0.8)
    a.set_xticks(range(1, 19)); a.set_xlabel("Bus (main feeder)"); a.set_ylabel("Voltage (pu)"); a.legend(frameon=False, fontsize=6.5)
    a.set_title("(a)", loc="left", fontsize=8)
    for i, bus in enumerate([6, 18, 33]):
        for mode, ls in [("pf1", "-"), ("0.9lag", "--")]:
            d = l[(l.bus == bus) & (l["mode"] == mode)]
            b.plot(d.P_MW, d.losses_kW, ls=ls, color=C[i], lw=2 if ls == "-" else 1.5,
                   label=f"Bus {bus}" if mode == "pf1" else None)
    b.axhline(l[l.P_MW == 0].losses_kW.iloc[0], color="#555", lw=0.8, ls=":")
    b.set_xlabel("CHP injection (MW)"); b.set_ylabel("Feeder losses (kW)")
    b.legend(frameon=False, fontsize=6.5, title="solid pf 1, dashed 0.9 lag", title_fontsize=6.5)
    b.set_title("(b)", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig9_voltage_losses.png"); plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    for f in (fig5, fig6, fig7, fig8b, fig9):
        f()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
