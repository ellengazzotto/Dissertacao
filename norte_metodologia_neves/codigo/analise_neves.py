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
Y = "AD"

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

# ---------- Projection on RF LOO curves ----------
def trend_fits(t, y):
    """Fit linear, parabola, exponential, logarithmic on (t, y). Return dict."""
    fits = {}
    # linear
    b = np.polyfit(t, y, 1); fits["Linear"] = (lambda x, b=b: np.polyval(b, x), b)
    # parabola
    c = np.polyfit(t, y, 2); fits["Parábola"] = (lambda x, c=c: np.polyval(c, x), c)
    # exponential: y = a*exp(b t) via log-linear fit (y>0)
    yy = np.where(y > 0, y, np.nan)
    m = ~np.isnan(yy)
    bb = np.polyfit(t[m], np.log(yy[m]), 1)
    fits["Exponencial"] = (lambda x, bb=bb: np.exp(np.polyval(bb, x)), bb)
    # logarithmic: y = a + b ln t
    lb = np.polyfit(np.log(t), y, 1)
    fits["Logarítmica"] = (lambda x, lb=lb: np.polyval(lb, np.log(x)), lb)
    return fits

def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))

def choose_trend(years, curve, horizon=50):
    t = years - 2000.0
    best = None
    for name, (f, coef) in trend_fits(t, curve).items():
        fitted = f(t)
        s = r2(curve, fitted)
        xs = np.arange(t[-1], horizon + 1, dtype=float)  # from last observed year to 2050
        ys = f(xs)
        if np.any(np.diff(ys) < -1e-9):
            continue  # decreases between last observed year and 2050 -> excluded
        if best is None or s > best["r2"]:
            best = {"func": name, "r2": s, "y2050": float(f(50.0)), "f": f}
    return best

def holt(series, seasonal=None, periods=None, h=25):
    model = ExponentialSmoothing(series, trend="add", seasonal=seasonal,
                                 seasonal_periods=periods, initialization_method="estimated")
    fit = model.fit()
    return np.asarray(fit.forecast(h))

years = np.arange(2001, 2026).astype(float)
for uf in ESTADOS:
    g = df[df.Estado == uf].sort_values("Ano")
    real = g["AD"].values.astype(float)
    curve = rf_curves[uf]
    best = choose_trend(years, curve)
    hw0 = holt(real)
    hw5 = holt(real, seasonal="add", periods=5)
    hw10 = holt(real, seasonal="add", periods=10)
    res["projecao"][uf] = {
        "funcao": best["func"], "r2_RF": best["r2"],
        "real_2025": float(real[-1]),
        "ls_2050": best["y2050"],
        "hw0_2050": float(hw0[-1]),
        "hw5_2050": float(hw5[-1]),
        "hw10_2050": float(hw10[-1]),
        "rf_curve_last": float(curve[-1]),
    }

# Norte: trend on summed RF curve
norte_curve = np.sum([rf_curves[u] for u in ESTADOS], axis=0)
norte_real = df.groupby("Ano")["AD"].sum().values.astype(float)
bn = choose_trend(years, norte_curve)
res["projecao"]["Norte"] = {
    "funcao": bn["func"], "r2_RF": bn["r2"], "real_2025": float(norte_real[-1]),
    "ls_2050": bn["y2050"],
    "hw0_2050": float(holt(norte_real)[-1]),
    "hw5_2050": float(holt(norte_real, seasonal="add", periods=5)[-1]),
    "hw10_2050": float(holt(norte_real, seasonal="add", periods=10)[-1]),
    "rf_curve_last": float(norte_curve[-1]),
}

# ---------- Validation: fit to 2001–2023, forecast 2025 ----------
mask = years <= 2023
for uf in ESTADOS + ["Norte"]:
    if uf == "Norte":
        real_all = norte_real
        # Norte: refit LOO RF curve on summed states would need per-state refits; use sum of state curves
        curves_val = []
        for u in ESTADOS:
            gu = df[df.Estado == u].sort_values("Ano")
            Xu = gu[X_COLS].values.astype(float)[mask]
            yu = gu["AD"].values.astype(float)[mask]
            pred = np.zeros(len(yu))
            for tr_i, te_i in LeaveOneOut().split(Xu):
                m = RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=2,
                                          **res["estados"][u]["RF"]["params"])
                m.fit(Xu[tr_i], yu[tr_i]); pred[te_i] = m.predict(Xu[te_i])
            curves_val.append(pred)
        curve_v = np.sum(curves_val, axis=0)
        target = norte_real[-1]
        forecast_base = norte_real[mask]
    else:
        gu = df[df.Estado == uf].sort_values("Ano")
        real_all = gu["AD"].values.astype(float)
        Xu = gu[X_COLS].values.astype(float)[mask]
        yu = real_all[mask]
        curve_v = np.zeros(len(yu))
        for tr_i, te_i in LeaveOneOut().split(Xu):
            m = RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=2,
                                      **res["estados"][uf]["RF"]["params"])
            m.fit(Xu[tr_i], yu[tr_i]); curve_v[te_i] = m.predict(Xu[te_i])
        target = real_all[-1]
        forecast_base = yu
    yrs_v = years[mask]
    cands = {}
    bestv = choose_trend(yrs_v, curve_v, horizon=50)
    if bestv is not None:
        cands[f"{bestv['func']} (curva RF)"] = float(bestv["f"](25.0))
    cands["Holt-Winters sem sazonalidade"] = float(holt(forecast_base, h=2)[-1])
    cands["Holt-Winters saz. 5"] = float(holt(forecast_base, seasonal="add", periods=5, h=2)[-1])
    cands["Holt-Winters saz. 10"] = float(holt(forecast_base, seasonal="add", periods=10, h=2)[-1])
    errs = {k: abs(v - target) / target * 100 for k, v in cands.items()}
    bestk = min(errs, key=errs.get)
    res["validacao"][uf] = {"previsoes_2025": cands, "erros_pct": errs,
                            "melhor": bestk, "erro_melhor_pct": errs[bestk],
                            "real_2025": float(target)}

with open(OUT, "w") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
print("ok", OUT)
