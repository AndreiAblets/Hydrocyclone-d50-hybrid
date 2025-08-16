
import argparse
import os
import re
import math
import json
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from hydro_core import HybridModel, LogisticWrapper, clip01, isotonic_monotone, logistic_curve, make_set_features, _interp_d50, estimate_group_d50_k_from_data, compute_d50_for_set

import joblib

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def norm_text(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    t = str(x).strip().lower()
    t = t.replace("µm","um").replace("μm","um")
    t = re.sub(r"\s+"," ", t)
    return t


def rmse(y_true, y_pred, sample_weight=None) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred, sample_weight=sample_weight))

def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = RANDOM_SEED) -> Tuple[float,float]:
    """Nonparametric bootstrap CI for a mean."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    boots = []
    for _ in range(n_boot):
        s = rng.choice(v, size=len(v), replace=True)
        boots.append(np.nanmean(s))
    lo = float(np.nanpercentile(boots, 100*alpha/2))
    hi = float(np.nanpercentile(boots, 100*(1-alpha/2)))
    return lo, hi


# ----------------------
# Loaders (CSV)
# ----------------------
def load_feed_csv(feed_path: str) -> Optional[pd.DataFrame]:
    if not feed_path or not os.path.exists(feed_path):
        return None
    df = pd.read_csv(feed_path)
    # dp column
    dp_col = None
    for c in df.columns:
        t = norm_text(c) or ""
        if ("dp" in t or "diameter" in t) and "um" in t:
            dp_col = c; break
    if dp_col is None and "Dp (µm)" in df.columns:
        dp_col = "Dp (µm)"
    if dp_col is None:
        # feed sheet is optional for weights; return None if malformed
        return None
    out = pd.DataFrame()
    out["Dp (um)"] = pd.to_numeric(df[dp_col], errors="coerce")

    # individual volume fraction (weights per size)
    ivf_col = None
    for c in df.columns:
        t = norm_text(c) or ""
        if "individual" in t and "fraction" in t:
            ivf_col = c; break
    if ivf_col is not None:
        ivf = pd.to_numeric(df[ivf_col], errors="coerce")
        if np.nanmax(ivf.values) > 1.0:  # percents → unit fraction
            ivf = ivf/100.0
        out["Individual volume fraction"] = ivf

    # optional accumulated / inlet mean diameter are ignored here
    out = out[out["Dp (um)"].notna()].reset_index(drop=True)
    return out

def _pick_dp_series(df: pd.DataFrame) -> pd.Series:
    """Pick exactly one dp column. If several candidates exist, prefer the one with most non-nulls."""
    candidates = []
    if "dp" in df.columns:
        candidates.append("dp")
    for c in df.columns:
        t = norm_text(c) or ""
        if (("dp" in t or "diameter" in t) and "um" in t) or t.strip() in ("dp_um","dp (um)"):
            candidates.append(c)
    seen = set(); cand = []
    for c in candidates:
        if c not in seen and c in df.columns:
            seen.add(c); cand.append(c)
    if not cand and "Predicted" in df.columns:
        return pd.to_numeric(df["Predicted"], errors="coerce")
    if not cand:
        raise RuntimeError("Config CSV: no dp column found.")
    # choose with most notna
    counts = [(c, pd.to_numeric(df[c], errors="coerce").notna().sum()) for c in cand]
    counts.sort(key=lambda x: (-x[1], cand.index(x[0])))
    return pd.to_numeric(df[counts[0][0]], errors="coerce")

def _pick_reduced_under_column(df: pd.DataFrame) -> str:
    """Pick the 'Reduced Granulometric Efficiency Underflow' column (prefer a Predicted-labelled if fuller)."""
    exact = [c for c in df.columns if "Reduced Granulometric Efficiency Underflow" in c]
    if not exact:
        for c in df.columns:
            t = norm_text(c) or ""
            if "reduced" in t and "underflow" in t:
                exact.append(c)
    if not exact:
        raise RuntimeError("Config CSV: 'Reduced Granulometric Efficiency Underflow' not found.")
    def score(col):
        s = pd.to_numeric(df[col], errors="coerce")
        nn = s.notna().sum()
        t = norm_text(col) or ""
        pred_bonus = 1 if "predicted" in t else 0
        return (pred_bonus, nn)
    exact.sort(key=lambda c: score(c), reverse=True)
    return exact[0]

def load_config_csv(config_path: str) -> pd.DataFrame:
    df = pd.read_csv(config_path)
    # normalize setting names
    rename = {}
    for c in df.columns:
        t = norm_text(c) or ""
        if "underflow" in t and "opening" in t: rename[c] = "apex_mm"
        if "vortex" in t and "finder" in t:     rename[c] = "vortex_mm"
        if t.strip()=="vortex":                 rename[c] = "vortex_mm"
        if "pressure" in t or "pressao" in t or "pressão" in t:
            rename[c] = "pressure_bar"
        if t.strip()=="sheet":                  rename[c] = "sheet"
    df = df.rename(columns=rename)
    if "sheet" not in df.columns:
        df["sheet"] = "Configurations"

    for k in ("apex_mm","vortex_mm","pressure_bar"):
        if k not in df.columns:
            # try alternatives
            alt = None
            for c in df.columns:
                t = norm_text(c) or ""
                if k=="apex_mm" and "apex" in t: alt=c; break
                if k=="vortex_mm" and "vortex" in t: alt=c; break
                if k=="pressure_bar" and ("pressure" in t or "pressao" in t or "pressão" in t):
                    alt=c; break
            if alt is None:
                raise RuntimeError(f"Config CSV: required column '{k}' is missing.")
            df[k] = df[alt]
        df[k] = pd.to_numeric(df[k], errors="coerce")

    dp_series = _pick_dp_series(df)
    ru_col = _pick_reduced_under_column(df)
    ru = pd.to_numeric(df[ru_col], errors="coerce")
    if np.nanmax(ru.values) > 1.2:  # percents → unit fraction
        ru = ru/100.0
    ru = clip01(ru.values)

    out = pd.DataFrame({
        "sheet": df["sheet"],
        "apex_mm": pd.to_numeric(df["apex_mm"], errors="coerce"),
        "vortex_mm": pd.to_numeric(df["vortex_mm"], errors="coerce"),
        "pressure_bar": pd.to_numeric(df["pressure_bar"], errors="coerce"),
        "dp_um": pd.to_numeric(dp_series, errors="coerce"),
        "reduced_under": ru
    })
    out = out.dropna(subset=["apex_mm","vortex_mm","pressure_bar","dp_um","reduced_under"]).reset_index(drop=True)
    return out

def load_summary_csv(summary_path: Optional[str]) -> pd.DataFrame:
    if summary_path is None or not os.path.exists(summary_path):
        return pd.DataFrame()
    try:
        return pd.read_csv(summary_path)
    except Exception:
        return pd.DataFrame()




def bootstrap_d50_ci_group(g: pd.DataFrame, n_boot: int = 800, alpha: float = 0.05) -> Tuple[float,float,float,str]:
    """Return (m_hat, lo, hi, censor). For censored groups lo=hi=m_hat."""
    g2 = g.dropna(subset=["dp_um","reduced_under"]).sort_values("dp_um")
    x = g2["dp_um"].values.astype(float)
    y = g2["reduced_under"].values.astype(float)
    if len(x) < 3:
        m,k = estimate_group_d50_k_from_data(g2)
        return m, m, m, ''
    y_iso = isotonic_monotone(x, y, sample_weight=None)
    m_hat, censor = _interp_d50(x, y_iso)
    if censor in ('>','<'):
        return float(m_hat), float(m_hat), float(m_hat), censor
    rng = np.random.default_rng(RANDOM_SEED)
    boots = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]; yb = y[idx]
        order = np.argsort(xb); xb = xb[order]; yb = yb[order]
        yb_iso = isotonic_monotone(xb, yb, sample_weight=None)
        mb,_ = _interp_d50(xb, yb_iso)
        boots.append(mb)
    lo = float(np.nanpercentile(boots, 100*alpha/2))
    hi = float(np.nanpercentile(boots, 100*(1-alpha/2)))
    return float(m_hat), lo, hi, ''

def group_key(df: pd.DataFrame) -> pd.Series:
    return df[["apex_mm","vortex_mm","pressure_bar"]].astype(str).agg("|".join, axis=1)

def run_cv_logistic_only(df_long: pd.DataFrame, n_splits: int = 5, label: str = "Logistic-only"):
    groups = group_key(df_long); uniq = groups.unique()
    n_splits = min(n_splits, len(uniq)) if len(uniq) >= 2 else 2
    gkf = GroupKFold(n_splits=n_splits)
    metrics = []; all_pred = np.zeros(len(df_long), dtype=float)
    for fold, (tr, te) in enumerate(gkf.split(df_long, groups=groups), start=1):
        tr_df = df_long.iloc[tr].reset_index(drop=True)
        te_df = df_long.iloc[te].reset_index(drop=True)
        # fit base d50,k models
        recs = []
        for (a,v,p), g in tr_df.groupby(["apex_mm","vortex_mm","pressure_bar"]):
            m,k = estimate_group_d50_k_from_data(g)
            recs.append({"apex_mm":a, "vortex_mm":v, "pressure_bar":p, "d50":m, "k":k})
        gp = pd.DataFrame(recs)
        Xg_tr = make_set_features(gp[["apex_mm","vortex_mm","pressure_bar"]], raw_only=False)
        d50_lr = LinearRegression().fit(Xg_tr, gp["d50"].values)
        k_lr   = LinearRegression().fit(Xg_tr, gp["k"].values)
        # predict logistic
        Xg_te = make_set_features(te_df[["apex_mm","vortex_mm","pressure_bar"]], raw_only=False)
        m_hat = d50_lr.predict(Xg_te); k_hat = np.maximum(1e-6, k_lr.predict(Xg_te))
        y_pred = logistic_curve(te_df["dp_um"].values, m_hat, k_hat)
        y_true = te_df["reduced_under"].values.astype(float)
        metrics.append({"variant": label, "fold": fold, "rmse": rmse(y_true, y_pred), "r2": r2_score(y_true, y_pred), "n_test": len(te_df)})
        all_pred[te] = y_pred
        print(f"[cv:{label}] Fold {fold}: RMSE={rmse(y_true, y_pred):.4f}, R2={r2_score(y_true, y_pred):.4f}, n={len(te_df)}")
    return pd.DataFrame(metrics), all_pred

def run_cv_hybrid(df_long: pd.DataFrame, feed_df: Optional[pd.DataFrame],
                  residual_kind: str, enforce_monotone: bool,
                  n_splits: int = 5, label: str = "Hybrid"):
    groups = group_key(df_long); uniq = groups.unique()
    n_splits = min(n_splits, len(uniq)) if len(uniq) >= 2 else 2
    gkf = GroupKFold(n_splits=n_splits)
    metrics = []; all_pred = np.zeros(len(df_long), dtype=float)
    for fold, (tr, te) in enumerate(gkf.split(df_long, groups=groups), start=1):
        tr_df = df_long.iloc[tr].reset_index(drop=True)
        te_df = df_long.iloc[te].reset_index(drop=True)
        model = HybridModel(residual_kind=residual_kind, enforce_monotone=enforce_monotone)
        model.fit(tr_df, feed_df=feed_df, raw_only_base=False)
        y_true = te_df["reduced_under"].values.astype(float)
        y_pred = model.predict(te_df, raw_only_base=False)
        metrics.append({"variant": label, "fold": fold, "rmse": rmse(y_true, y_pred), "r2": r2_score(y_true, y_pred), "n_test": len(te_df)})
        all_pred[te] = y_pred
        print(f"[cv:{label}] Fold {fold}: RMSE={rmse(y_true, y_pred):.4f}, R2={r2_score(y_true, y_pred):.4f}, n={len(te_df)}")
    return pd.DataFrame(metrics), all_pred

def summarize_cv(cv_table: pd.DataFrame, oof_preds_by_variant: Dict[str, np.ndarray], y_true: np.ndarray) -> pd.DataFrame:
    rows = []
    for variant, sub in cv_table.groupby("variant"):
        rmse_vals = sub["rmse"].values
        lo, hi = bootstrap_ci(rmse_vals, n_boot=1000, alpha=0.05)
        rmse_mean = float(np.mean(rmse_vals))
        rmse_median = float(np.median(rmse_vals))
        # pooled R2 using concatenated oof predictions
        if variant in oof_preds_by_variant:
            r2_pooled = float(r2_score(y_true, oof_preds_by_variant[variant]))
        else:
            r2_pooled = float("nan")
        rows.append({
            "variant": variant,
            "rmse_mean": rmse_mean,
            "rmse_ci_lo": lo,
            "rmse_ci_hi": hi,
            "rmse_median": rmse_median,
            "r2_pooled": r2_pooled
        })
    return pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True)




def optimize_setpoints(model, df_long: pd.DataFrame, target_d50: float, top_k: int = 20) -> pd.DataFrame:
    apex_vals = sorted(df_long["apex_mm"].dropna().unique().tolist())
    vortex_vals = sorted(df_long["vortex_mm"].dropna().unique().tolist())
    pressure_vals = sorted(df_long["pressure_bar"].dropna().unique().tolist())
    dp_min = float(np.nanmin(df_long["dp_um"])); dp_max = float(np.nanmax(df_long["dp_um"]))
    rows = []
    for a in apex_vals:
        for v in vortex_vals:
            for p in pressure_vals:
                d50 = compute_d50_for_set(model, a, v, p, dp_min, dp_max, n_grid=400)
                rows.append({"apex_mm":a,"vortex_mm":v,"pressure_bar":p,"d50_um":d50,"abs_err":abs(d50-target_d50)})
    cand = pd.DataFrame(rows).sort_values("abs_err").head(top_k).reset_index(drop=True)
    return cand

def _sigma_from_ci(lo: float, hi: float) -> float:
    """Approximate sigma from 95% CI assuming normal: width ≈ 3.92σ."""
    return max(1e-6, (hi - lo) / 3.92)

def probability_hit_map_apex_pressure(model, df_long: pd.DataFrame,
                                      target_d50: float, delta_um: float,
                                      fixed_vortex: Optional[float] = None) -> pd.DataFrame:
    """
    For a grid of (apex, pressure) at fixed vortex, compute P(|d50 - target| <= delta).
    Sigma(d50) per setting is approximated from nearest observed group's bootstrap CI;
    fallback: global median sigma.
    """
    # observed group CIs
    dp_min = float(np.nanmin(df_long["dp_um"])); dp_max = float(np.nanmax(df_long["dp_um"]))
    ci_map = {}
    sigmas = []
    for (a,v,p), g in df_long.groupby(["apex_mm","vortex_mm","pressure_bar"]):
        m_obs, lo, hi, censor = bootstrap_d50_ci_group(g, n_boot=400, alpha=0.05)
        if censor == '':
            ci_map[(a,v,p)] = (lo, hi)
            sigmas.append(_sigma_from_ci(lo, hi))
    sigma_global = float(np.median(sigmas)) if len(sigmas)>0 else 1.0

    # grid
    apex_vals = sorted(df_long["apex_mm"].dropna().unique().tolist())
    pressure_vals = sorted(df_long["pressure_bar"].dropna().unique().tolist())
    if fixed_vortex is None:
        fixed_vortex = float(df_long["vortex_mm"].mode().iat[0])

    out = []
    for a in apex_vals:
        for p in pressure_vals:
            d50 = compute_d50_for_set(model, a, fixed_vortex, p, dp_min, dp_max, n_grid=400)
            # pick sigma
            sigma = None
            if (a,fixed_vortex,p) in ci_map:
                lo, hi = ci_map[(a,fixed_vortex,p)]
                sigma = _sigma_from_ci(lo, hi)
            else:
                # nearest observed by L1 distance in settings
                nearest = None; dist = float("inf")
                for (a2,v2,p2), (lo,hi) in ci_map.items():
                    d = abs(a-a2) + abs(fixed_vortex-v2) + abs(p-p2)
                    if d < dist:
                        dist = d; nearest = (lo,hi)
                sigma = _sigma_from_ci(*nearest) if nearest else sigma_global
            # probability under Normal(mu=d50, sigma) to be within [target±delta]
            if sigma <= 0:
                prob = float(0.0)
            else:
                from math import erf, sqrt
                z_hi = (target_d50 + delta_um - d50) / (sigma * math.sqrt(2))
                z_lo = (target_d50 - delta_um - d50) / (sigma * math.sqrt(2))
                prob = 0.5*(erf(z_hi) - erf(z_lo))
            out.append({"apex_mm":a, "pressure_bar":p, "vortex_mm":fixed_vortex,
                        "prob_hit": max(0.0, min(1.0, float(prob)))})
    return pd.DataFrame(out)

def run_pipeline(config_csv: str, feed_csv: str, summary_csv: Optional[str], out_dir: str,
                 target_list: Optional[List[float]] = None, delta_um: float = 1.0,
                 run_ablations: bool = True):
    ensure_dir(out_dir)
    # Load
    df_long = load_config_csv(config_csv)
    df_long.to_csv(os.path.join(out_dir,"long_dataset.csv"), index=False)
    feed_df = load_feed_csv(feed_csv)
    if feed_df is not None:
        feed_df.to_csv(os.path.join(out_dir,"feed_clean.csv"), index=False)
    df_summary = load_summary_csv(summary_csv)
    if df_summary is not None and not df_summary.empty:
        df_summary.to_csv(os.path.join(out_dir,"summaries_by_config.csv"), index=False)

    # CV: ablations
    cv_rows = []; pred_cache = {}
    cv_tbl_log, preds_log = run_cv_logistic_only(df_long, n_splits=5, label="Logistic-only")
    cv_rows.append(cv_tbl_log); pred_cache["Logistic-only"] = preds_log
    if run_ablations:
        for rk, mono, label in [
            ("gbr", False, "Hybrid (GBR, no isotonic)"),
            ("gbr", True,  "Hybrid (GBR, isotonic)"),
            ("extratrees", True, "Hybrid (ExtraTrees, isotonic)"),
            ("histgb", True, "Hybrid (HistGB, isotonic)"),
        ]:
            cv_tbl, preds = run_cv_hybrid(df_long, feed_df, residual_kind=rk, enforce_monotone=mono, n_splits=5, label=label)
            cv_rows.append(cv_tbl); pred_cache[label] = preds
    cv_table = pd.concat(cv_rows, ignore_index=True)
    cv_table.to_csv(os.path.join(out_dir,"model_cv_report.csv"), index=False)

    # CV summary (mean±CI and median RMSE, pooled R2)
    y_true_all = df_long["reduced_under"].values.astype(float)
    cv_summary = summarize_cv(cv_table, pred_cache, y_true_all)
    cv_summary.to_csv(os.path.join(out_dir,"model_cv_summary.csv"), index=False)

    # Select best by mean RMSE
    best_variant = cv_summary.iloc[0]["variant"]

    # Fit the best on full data
    if best_variant == "Logistic-only":
        recs = []
        for (a,v,p), g in df_long.groupby(["apex_mm","vortex_mm","pressure_bar"]):
            m,k = estimate_group_d50_k_from_data(g)
            recs.append({"apex_mm":a,"vortex_mm":v,"pressure_bar":p,"d50":m,"k":k})
        gp = pd.DataFrame(recs)
        Xg = make_set_features(gp[["apex_mm","vortex_mm","pressure_bar"]], raw_only=False)
        d50_lr = LinearRegression().fit(Xg, gp["d50"].values)
        k_lr   = LinearRegression().fit(Xg, gp["k"].values)
        best_model = LogisticWrapper(d50_lr, k_lr)
        y_hat = best_model.predict(df_long)
    else:
        kind = "gbr"; mono = True
        if "ExtraTrees" in best_variant: kind="extratrees"; mono=True
        elif "HistGB" in best_variant:   kind="histgb";    mono=True
        elif "no isotonic" in best_variant: kind="gbr";     mono=False
        best_model = HybridModel(residual_kind=kind, enforce_monotone=mono)
        best_model.fit(df_long, feed_df=feed_df, raw_only_base=False)
        y_hat = best_model.predict(df_long)

    # Save predictions & best model
    df_pred = df_long.copy(); df_pred["pred_reduced_under"] = y_hat
    df_pred.to_csv(os.path.join(out_dir,"long_with_predictions.csv"), index=False)
    joblib.dump({"variant": best_variant, "model": best_model}, os.path.join(out_dir,"best_model.joblib"))

    # d50 per configuration (with CI and censor)
    dp_min = float(np.nanmin(df_long["dp_um"])); dp_max = float(np.nanmax(df_long["dp_um"]))
    rows = []
    for (a,v,p), g in df_long.groupby(["apex_mm","vortex_mm","pressure_bar"]):
        m_obs, lo, hi, censor = bootstrap_d50_ci_group(g, n_boot=800, alpha=0.05)
        m_pred = compute_d50_for_set(best_model, a, v, p, dp_min, dp_max, n_grid=400)
        rows.append({"apex_mm":a,"vortex_mm":v,"pressure_bar":p,
                     "d50_observed_um": m_obs, "d50_lo_um": lo, "d50_hi_um": hi, "censor": censor,
                     "d50_pred_um": m_pred, "abs_err": abs(m_pred-m_obs)})
    d50_by_cfg = pd.DataFrame(rows).sort_values(["apex_mm","vortex_mm","pressure_bar"]).reset_index(drop=True)
    d50_by_cfg.to_csv(os.path.join(out_dir,"d50_by_config.csv"), index=False)

    # One-target setpoint lists (top-20) for requested targets
    if target_list:
        for t in target_list:
            topk = optimize_setpoints(best_model, df_long, t, top_k=20)
            topk.to_csv(os.path.join(out_dir, f"setpoints_top20_d50_{int(round(t))}.csv"), index=False)

    # Robust probability-to-hit map for the median target in the list (if provided)
    if target_list:
        fixed_vortex = float(df_long["vortex_mm"].mode().iat[0])
        tgt = float(np.median(target_list))
        prob_map = probability_hit_map_apex_pressure(best_model, df_long, target_d50=tgt, delta_um=float(delta_um),
                                                     fixed_vortex=fixed_vortex)
        prob_map.to_csv(os.path.join(out_dir, f"prob_hit_map_apex_pressure_d50_{int(round(tgt))}_delta_{delta_um:.1f}.csv"),
                        index=False)

    # Also dump a tiny JSON with run meta
    meta = {
        "best_variant": best_variant,
        "targets": target_list,
        "delta_um": float(delta_um),
        "n_rows": int(len(df_long)),
        "n_configs": int(df_long[["apex_mm","vortex_mm","pressure_bar"]].drop_duplicates().shape[0])
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Hydrocyclone d50 hybrid pipeline (CSV).")
    p.add_argument("--config_csv", type=str, default="data/config_df.csv", help="Path to config_df.csv")
    p.add_argument("--feed_csv", type=str, default="data/feed_df.csv", help="Path to feed_df.csv (optional weights)")
    p.add_argument("--summary_csv", type=str, default="data/summary_df.csv", help="Path to summary_df.csv (optional)")
    p.add_argument("--out", type=str, default="out", help="Output directory")
    p.add_argument("--targets", type=str, default="10,12,15",
                   help="Comma-separated target d50 values in microns, e.g. '10,12,15'. Leave empty to skip.")
    p.add_argument("--delta_um", type=float, default=1.0, help="Tolerance Δ (microns) for robust hit probability.")
    p.add_argument("--run_ablations", type=int, default=1, help="1=do ablations, 0=minimal")
    args = p.parse_args()
    targets = None
    t = (args.targets or "").strip()
    if t:
        targets = [float(x) for x in t.split(",") if x.strip()]
    return args, targets

if __name__ == "__main__":
    args, targets = parse_args()
    run_pipeline(config_csv=args.config_csv,
                 feed_csv=args.feed_csv,
                 summary_csv=args.summary_csv,
                 out_dir=args.out,
                 target_list=targets,
                 delta_um=float(args.delta_um),
                 run_ablations=bool(args.run_ablations))
