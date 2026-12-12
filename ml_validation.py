"""Grouped cross-validation of literature HTC models (Section III-B, Fig. 3).

Requires the literature database (not redistributed here) as data/htc_literature.csv with columns:
  C, H, N, O, ash          feedstock composition (wt %, dry)
  temperature_C, time_min, bw_ratio
  yield_pct, hhv_est_MJkg  targets
  feedstock, publication   grouping labels
  is_typha                 1 for the 30 Typha rows of [8] (excluded from training)
Usage: python ml_validation.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from energy_chain import DATA, RESULTS

FEATURES = ["C", "H", "N", "O", "ash", "temperature_C", "time_min", "bw_ratio"]
TARGETS = ["yield_pct", "hhv_est_MJkg"]
MODELS = {
    "extra_trees": (ExtraTreesRegressor(random_state=0), {"n_estimators": [300], "min_samples_leaf": [1, 3]}),
    "random_forest": (RandomForestRegressor(random_state=0), {"n_estimators": [300], "min_samples_leaf": [1, 3]}),
    "gbr": (GradientBoostingRegressor(random_state=0), {"n_estimators": [200, 400], "max_depth": [2, 3]}),
    "svr": (make_pipeline(StandardScaler(), SVR()), {"svr__C": [1, 10, 100]}),
}


def channiwala_parikh(C, H, S, O, N, ash):
    """HHV (MJ/kg) from ultimate analysis, wt % dry [29]."""
    return 0.3491 * C + 1.1783 * H + 0.1005 * S - 0.1034 * O - 0.0151 * N - 0.0211 * ash


def cv_r2(X, y, groups, scheme, model, grid, seed):
    outer = (KFold(5, shuffle=True, random_state=seed) if scheme == "random"
             else GroupKFold(5, shuffle=True, random_state=seed))  # scikit-learn >= 1.6
    pred = np.empty_like(y)
    for tr, te in outer.split(X, y, None if scheme == "random" else groups):
        inner = (KFold(3, shuffle=True, random_state=seed) if scheme == "random"
                 else GroupKFold(3, shuffle=True, random_state=seed))
        gs = GridSearchCV(model, grid, cv=inner, scoring="r2")
        gs.fit(X[tr], y[tr], **({} if scheme == "random" else {"groups": groups[tr]}))
        pred[te] = gs.predict(X[te])
    return r2_score(y, pred)


def main(path=DATA / "htc_literature.csv", repeats=3):
    df = pd.read_csv(path)
    df = df[df.is_typha == 0].dropna(subset=FEATURES)
    rows = []
    for target in TARGETS:
        d = df.dropna(subset=[target])
        X, y = d[FEATURES].values, d[target].values
        for scheme, gcol in [("random", None), ("feedstock_held_out", "feedstock"), ("publication_held_out", "publication")]:
            groups = d[gcol].values if gcol else None
            for name, (m, grid) in MODELS.items():
                r2 = [cv_r2(X, y, groups, scheme, m, grid, rep) for rep in range(repeats)]
                rows.append(dict(target=target, scheme=scheme, model=name,
                                 r2_mean=np.mean(r2), r2_sd=np.std(r2, ddof=1), n=len(y)))
                print(rows[-1])
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / "ml_cross_validation_r2.csv", index=False)
    best = out.loc[out.groupby(["target", "scheme"]).r2_mean.idxmax()]
    best.to_csv(RESULTS / "fig3_best_model_r2.csv", index=False)


if __name__ == "__main__":
    main()
