import json, warnings, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, LeaveOneOut, KFold
from sklearn.metrics import r2_score
from sklearn.base import clone
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
SRC = sys.argv[1]
OUT = sys.argv[2]
SEED = 42

df = pd.read_excel(SRC, sheet_name="Base_tratada")
df = df.sort_values(["Estado", "Ano"]).reset_index(drop=True)
df["AD"] = df.groupby("Estado")["DESMAT"].cumsum()
ESTADOS = ["AC", "AM", "AP", "PA", "RO", "RR", "TO"]
X_COLS = ["REDE_ROD", "FOCOS", "APC", "VBP", "PIB_AGRO", "FCR", "BOV",
          "ACLP", "ACLT", "PROD_MILHO", "PROD_SOJA", "DESP_ORCAM", "EXP"]
Y = "DESMAT"

def make_models():
    return {
        "DT": (DecisionTreeRegressor(random_state=SEED),
               {"max_depth": [2, 3, 4, 5, None], "min_samples_leaf": [1, 2, 3]}),
        "KNN": (make_pipeline(StandardScaler(), KNeighborsRegressor()),
                {"kneighborsregressor__n_neighbors": [1, 2, 3, 4, 5, 7]}),
        "RF": (RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=2),
               {"max_depth": [None, 3, 5], "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", 0.5]}),
    }

def loo_eval(est, X, y, cv_grid, cv_obj):
    """GridSearch with cv_obj, then leave-one-out predictions with best params."""
    gs = GridSearchCV(est, cv_grid, cv=cv_obj, scoring="neg_mean_absolute_error")
    gs.fit(X, y)
    best = gs.best_estimator_
    preds = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = clone(best)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    err = np.abs(preds - y)
    return {
        "params": {k: (None if v is None else v) for k, v in gs.best_params_.items()},
        "mae": float(err.mean()),
        "sd_err": float(err.std(ddof=1)),
        "mae_pct_mean": float(err.mean() / y.mean()),
        "r2": float(r2_score(y, preds)),
        "pred": preds.tolist(),
        "best": best,
    }

def clean(p):
    return {k: v for k, v in p.items() if k != "best"}

res = {"estados": {}, "painel": {}, "correlacoes": {}, "importancia": {},
       "projecao": {}, "validacao": {}}

# ---------- Correlations ----------
corr_rows = {}
for uf, g in df.groupby("Estado"):
    row = {}
    for v in X_COLS + ["DESMAT"]:
        row[v] = {"pearson_AD": float(pearsonr(g[v], g["AD"])[0]),
                  "spearman_AD": float(spearmanr(g[v], g["AD"])[0]),
                  "pearson_DESMAT": float(pearsonr(g[v], g["DESMAT"])[0]),
                  "spearman_DESMAT": float(spearmanr(g[v], g["DESMAT"])[0])}
    corr_rows[uf] = row
res["correlacoes"] = corr_rows

# ---------- Per-state models ----------
cv_loo = LeaveOneOut()
rf_curves = {}
for uf in ESTADOS:
    g = df[df.Estado == uf]
    X = g[X_COLS].values.astype(float)
    y = g[Y].values.astype(float)
    out = {}
    for name, (est, grid) in make_models().items():
        r = loo_eval(est, X, y, grid, cv_loo)
        out[name] = clean(r)
        if name == "RF":
            rf_curves[uf] = np.array(r["pred"])
            rf_best_params = r["params"]
            rf_best = r["best"]
    # Importance: RF refit on all 25 obs with best params
    rf_full = RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=2,
                                    **{k: v for k, v in rf_best_params.items()})
    rf_full.fit(X, y)
    imp = dict(zip(X_COLS, (rf_full.feature_importances_ * 100).round(2).tolist()))
    res["importancia"][uf] = imp
    res["estados"][uf] = out

# ---------- Panel ----------
pan = df.copy()
dum = pd.get_dummies(pan["Estado"], prefix="UF", dtype=float)
Xp = pd.concat([pan[X_COLS].astype(float), dum], axis=1)
yp = pan[Y].values.astype(float)
cv5 = KFold(5, shuffle=True, random_state=SEED)
Xp_arr = Xp.values
for name, (est, grid) in make_models().items():
    r = loo_eval(est, Xp_arr, yp, grid, cv5)
    res["painel"][name] = clean(r)
    if name == "RF":
        rf_pan_params = r["params"]
rf_pan = RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=2, **rf_pan_params)
rf_pan.fit(Xp_arr, yp)
imp_p = dict(zip(Xp.columns, rf_pan.feature_importances_ * 100))
imp_p_agg = {c: round(float(imp_p[c]), 2) for c in X_COLS}
imp_p_agg["UF (dummies)"] = round(float(sum(imp_p[c] for c in dum.columns)), 2)
res["importancia"]["Painel"] = imp_p_agg


with open(OUT, "w") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
print("ok", OUT)
