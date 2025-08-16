import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def clip01(a: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.maximum(0.0, a))

def isotonic_monotone(dp: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> np.ndarray:
    order = np.argsort(dp)
    dp_s = dp[order]; y_s = y[order]
    sw = sample_weight[order] if sample_weight is not None else None
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    y_iso = iso.fit_transform(dp_s, y_s, sample_weight=sw)
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return y_iso[inv]

def logistic_curve(dp: np.ndarray, m: float, k: float) -> np.ndarray:
    z = (dp - m)*k
    with np.errstate(over='ignore'):
        y = 1.0/(1.0 + np.exp(-z))
    return clip01(y)

def make_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    X = pd.DataFrame(index=df.index)
    X["dp"] = pd.to_numeric(df["dp_um"], errors="coerce")
    X["apex"] = pd.to_numeric(df["apex_mm"], errors="coerce")
    X["vortex"] = pd.to_numeric(df["vortex_mm"], errors="coerce")
    X["pressure"] = pd.to_numeric(df["pressure_bar"], errors="coerce")
    X["dp2"] = X["dp"]**2
    X["dp3"] = X["dp"]**3
    X["dp_over_apex"] = X["dp"]/(X["apex"]+1e-9)
    X["dp_over_vortex"] = X["dp"]/(X["vortex"]+1e-9)
    X["apex_over_vortex"] = X["apex"]/(X["vortex"]+1e-9)
    X["pressure_over_vortex"] = X["pressure"]/(X["vortex"]+1e-9)
    X["pressure_over_apex"] = X["pressure"]/(X["apex"]+1e-9)
    X["dp_times_pressure"] = X["dp"]*X["pressure"]
    X["dp_times_apex"] = X["dp"]*X["apex"]
    X["dp_times_vortex"] = X["dp"]*X["vortex"]
    return X, list(X.columns)

def make_set_features(avp_df: pd.DataFrame, raw_only: bool = False) -> pd.DataFrame:
    Xg = avp_df[["apex_mm","vortex_mm","pressure_bar"]].copy()
    if not raw_only:
        Xg["apex_over_vortex"] = Xg["apex_mm"]/(Xg["vortex_mm"]+1e-9)
        Xg["pressure_over_vortex"] = Xg["pressure_bar"]/(Xg["vortex_mm"]+1e-9)
        Xg["pressure_over_apex"] = Xg["pressure_bar"]/(Xg["apex_mm"]+1e-9)
    return Xg

def _interp_d50(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    # normal crossing
    for i in range(len(x)-1):
        if (y[i] <= 0.5 <= y[i+1]) or (y[i] >= 0.5 >= y[i+1]):
            if y[i+1] != y[i]:
                frac = (0.5 - y[i])/(y[i+1]-y[i])
                return float(x[i] + frac*(x[i+1]-x[i])), ''
            return float(x[i]), ''
    # right/left censor
    if np.nanmax(y) < 0.5:
        return float(np.nanmax(x)), '>'
    if np.nanmin(y) > 0.5:
        return float(np.nanmin(x)), '<'
    return float(np.median(x)), ''

def estimate_group_d50_k_from_data(g: pd.DataFrame) -> Tuple[float,float]:
    g2 = g.dropna(subset=["dp_um","reduced_under"]).sort_values("dp_um")
    x = g2["dp_um"].values.astype(float)
    y = g2["reduced_under"].values.astype(float)
    if len(x) < 3:
        m = float(np.nanmedian(x)) if len(x)>0 else 50.0
        k = 0.05
        return m, k
    y_iso = isotonic_monotone(x, y, sample_weight=None)
    m, _ = _interp_d50(x, y_iso)
    # local slope near m
    slope = 0.0
    for i in range(len(x)-1):
        if x[i] <= m <= x[i+1]:
            if x[i+1] != x[i]:
                slope = (y_iso[i+1]-y_iso[i])/(x[i+1]-x[i])
            break
    if slope == 0.0:
        slope = (y_iso[-1]-y_iso[0])/(x[-1]-x[0] + 1e-9)
    k = max(1e-6, 4.0*abs(slope))
    return float(m), float(k)

def compute_d50_for_set(model, apex: float, vortex: float, pressure: float,
                        dp_min: float, dp_max: float, n_grid: int = 256) -> float:
    dp_grid = np.linspace(dp_min, dp_max, n_grid)
    df = pd.DataFrame({"apex_mm":apex,"vortex_mm":vortex,"pressure_bar":pressure,"dp_um":dp_grid})
    y = model.predict(df)
    for i in range(len(dp_grid)-1):
        if (y[i] <= 0.5 <= y[i+1]) or (y[i] >= 0.5 >= y[i+1]):
            if y[i+1] != y[i]:
                frac = (0.5 - y[i])/(y[i+1]-y[i])
                return float(dp_grid[i] + frac*(dp_grid[i+1]-dp_grid[i]))
            else:
                return float(dp_grid[i])
    if np.max(y) < 0.5: return float(dp_max)
    if np.min(y) > 0.5: return float(dp_min)
    return float(np.median(dp_grid))

# ---------- Models ----------
class HybridModel:
    """Logistic base (d50,k) + residual ML; optional post-hoc isotonic monotone per setting."""
    def __init__(self, residual_kind: str = "gbr", enforce_monotone: bool = True):
        self.residual_kind = residual_kind
        self.enforce_monotone = enforce_monotone
        self.base_d50_model = None
        self.base_k_model = None
        self.residual_model = None
        self.feature_names_ = None

    def _residual_estimator(self):
        if self.residual_kind == "gbr":
            return GradientBoostingRegressor(random_state=RANDOM_SEED, n_estimators=300, max_depth=3)
        if self.residual_kind == "extratrees":
            return ExtraTreesRegressor(random_state=RANDOM_SEED, n_estimators=600, max_depth=None, n_jobs=-1)
        if self.residual_kind == "histgb":
            return HistGradientBoostingRegressor(random_state=RANDOM_SEED, max_depth=None)
        return GradientBoostingRegressor(random_state=RANDOM_SEED)

    def _fit_base_params(self, df_train: pd.DataFrame, raw_only: bool = False):
        recs = []
        for (a,v,p), g in df_train.groupby(["apex_mm","vortex_mm","pressure_bar"], dropna=False):
            m,k = estimate_group_d50_k_from_data(g)
            recs.append({"apex_mm":a, "vortex_mm":v, "pressure_bar":p, "d50":m, "k":k})
        gp = pd.DataFrame(recs)
        Xg = make_set_features(gp[["apex_mm","vortex_mm","pressure_bar"]], raw_only=raw_only)
        self.base_d50_model = LinearRegression().fit(Xg, gp["d50"].values)
        self.base_k_model   = LinearRegression().fit(Xg, gp["k"].values)

    def fit(self, df_train: pd.DataFrame, feed_df: Optional[pd.DataFrame] = None, raw_only_base: bool = False):
 
        # 1) base params per setting
        self._fit_base_params(df_train, raw_only=raw_only_base)

        # 2) features + logistic baseline
        X, self.feature_names_ = make_features(df_train)
        Xg_rows = make_set_features(df_train[["apex_mm","vortex_mm","pressure_bar"]], raw_only=raw_only_base)
        m_hat = self.base_d50_model.predict(Xg_rows)
        k_hat = np.maximum(1e-6, self.base_k_model.predict(Xg_rows))
        baseline = logistic_curve(df_train["dp_um"].values, m_hat, k_hat)

        y = df_train["reduced_under"].values.astype(float)
        resid = y - baseline

        # 3) sample weights from feed (robust to µ/μ, percent vs fraction)
        sample_weight = None
        if feed_df is not None and len(feed_df) > 0:
            # canonicalize column names to lower and µ->u
            cols_map = {str(c).lower().replace("µ","u").replace("μ","u"): c for c in feed_df.columns}
            # find dp column
            dp_col = next((cols_map[k] for k in cols_map if ("dp" in k and "um" in k)), None)
            # find individual volume fraction column
            w_col  = next((cols_map[k] for k in cols_map if ("individual" in k and "fraction" in k)), None)

            if dp_col is not None and w_col is not None:
                feed_dp = np.round(pd.to_numeric(feed_df[dp_col], errors="coerce").values, 6)
                feed_w  = pd.to_numeric(feed_df[w_col], errors="coerce").values
                # if looks like percents -> convert to 0..1
                feed_w = np.where(feed_w > 1.2, feed_w/100.0, feed_w)

                # direct mapping dp->weight
                mask = np.isfinite(feed_dp) & np.isfinite(feed_w)
                fdp = feed_dp[mask]; fw = feed_w[mask]
                if fdp.size > 0:
                    w_map = dict(zip(fdp, fw))
                    dp_round = np.round(df_train["dp_um"].values.astype(float), 6)
                    w = np.array([w_map.get(d, np.nan) for d in dp_round], dtype=float)

                    # if many NaNs, do nearest-neighbour mapping
                    if np.isnan(w).mean() > 0.2:
                        fidx = np.argsort(fdp)
                        fdp_s, fw_s = fdp[fidx], fw[fidx]
                        def nearest(val):
                            j = np.argmin(np.abs(fdp_s - val))
                            return fw_s[j]
                        w = np.array([nearest(d) if np.isfinite(d) else np.nan for d in dp_round], dtype=float)

                    if np.isfinite(w).sum() > 0:
                        w = np.where(np.isfinite(w), w, np.nanmean(w))
                        # normalize so that mean weight ≈ 1
                        w = w / (np.nanmean(w) + 1e-12)
                        sample_weight = w
                        # optional: quick log to confirm usage
                        print(f"[weights] matched={np.isfinite(w).sum()}/{len(w)}, mean={float(np.nanmean(w)):.3f}, std={float(np.nanstd(w)):.3f}")

        # 4) create residual model and fit once (IMPORTANT: create before .fit)
        self.residual_model = self._residual_estimator()
        self.residual_model.fit(X.values, resid, sample_weight=sample_weight)


    def predict_baseline(self, df: pd.DataFrame, raw_only_base: bool = False) -> np.ndarray:
        Xg_rows = make_set_features(df[["apex_mm","vortex_mm","pressure_bar"]], raw_only=raw_only_base)
        m_hat = self.base_d50_model.predict(Xg_rows)
        k_hat = np.maximum(1e-6, self.base_k_model.predict(Xg_rows))
        return logistic_curve(df["dp_um"].values, m_hat, k_hat)

    def _predict_raw(self, df: pd.DataFrame, raw_only_base: bool = False) -> np.ndarray:
        baseline = self.predict_baseline(df, raw_only_base=raw_only_base)
        X,_ = make_features(df)
        resid = self.residual_model.predict(X.values)
        return clip01(baseline + resid)

    def predict(self, df: pd.DataFrame, raw_only_base: bool = False) -> np.ndarray:
        y_raw = self._predict_raw(df, raw_only_base=raw_only_base)
        if not self.enforce_monotone:
            return y_raw
        out = np.zeros_like(y_raw)
        df2 = df.reset_index(drop=True).copy()
        df2["y_raw"] = y_raw
        for _, g in df2.groupby(["apex_mm","vortex_mm","pressure_bar"], dropna=False, sort=False):
            idx = g.index.values
            x = g["dp_um"].values.astype(float)
            y = g["y_raw"].values.astype(float)
            y_iso = isotonic_monotone(x, y, sample_weight=None)
            out[idx] = y_iso
        return clip01(out)

class LogisticWrapper:
    """Baseline-only wrapper so plotting can call .predict() and .predict_baseline()."""
    def __init__(self, d50_lr: LinearRegression, k_lr: LinearRegression):
        self.d50_lr = d50_lr
        self.k_lr = k_lr
    def predict(self, df: pd.DataFrame, raw_only_base: bool = False) -> np.ndarray:
        Xg_rows = make_set_features(df[["apex_mm","vortex_mm","pressure_bar"]], raw_only=False)
        m_hat = self.d50_lr.predict(Xg_rows)
        k_hat = np.maximum(1e-6, self.k_lr.predict(Xg_rows))
        return logistic_curve(df["dp_um"].values, m_hat, k_hat)
    def predict_baseline(self, df: pd.DataFrame, raw_only_base: bool = False) -> np.ndarray:
        return self.predict(df, raw_only_base=raw_only_base)
