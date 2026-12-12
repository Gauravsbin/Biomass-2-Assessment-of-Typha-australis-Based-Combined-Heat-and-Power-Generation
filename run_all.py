"""Regenerate every results CSV and figure of the results section (about 2 min on a laptop)."""
import decision_framework, energy_chain, figures, hosting_capacity, uncertainty

if __name__ == "__main__":
    energy_chain.main()          # Section V   -> Table IV
    uncertainty.main()           # Section VI  -> Monte Carlo, Sobol (Figs. 6-7)
    hosting_capacity.main()      # Section VII -> Tables VI-VII, Figs. 8-9
    decision_framework.main()    # Section VII-D -> Tables VIII-IX
    figures.main()
