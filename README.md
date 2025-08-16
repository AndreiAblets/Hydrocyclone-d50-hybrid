# Hydrocyclone d50 Hybrid

**Purpose.** Learn a physics-informed hybrid model of the hydrocyclone partition curve and the cut size $d_{50}$, then produce advisory setpoints for a target $d_{50}^\*$. Input is a set of CSV files extracted from a public hydrocyclone dataset; output is a fully reproducible set of CSV reports and a serialized best model.

## Data

Source dataset (public, CC BY 4.0):
**Hydrocyclone performance for bentonite clay purification**, Mendeley Data, Version 2 — AKW RWK-42L hydrocyclone; experimental and numerical results including granulometric and global efficiencies, particle volume fraction, liquid ratio, feed flow; plus a water–air transient simulation note. 
Link: [https://data.mendeley.com/datasets/vt3hthxstk/2](https://data.mendeley.com/datasets/vt3hthxstk/2)

**What is in `data/`:**

* `config_df.csv` — long table of per-particle observations:

* `feed_df.csv` — feed size distribution (used as per-size weights):

* `summary_df.csv` — per-configuration aggregates (e.g., liquid ratio, total efficiencies). Used for sanity checks, not for training.

## Method

* **Target.** Underflow fraction (*reduced underflow efficiency*, 0..1) as a function of settings and particle size.
* **Base (physics-informed).** Logistic S-curve $y(d)=\{1+\exp[-k(d-d_{50})]\}^{-1}$.

  * For each configuration, apply isotonic regression along $d$ to obtain a monotone empirical curve, then estimate $(d_{50},k)$.
  * Regress $(d_{50},k)$ from settings $(\text{apex},\text{vortex},\text{pressure})$ to enable generalization across unseen configurations.
* **Residual ML.** Tree-based regressor (GBR / ExtraTrees / HistGB) on engineered and dimensionless features (e.g., $d$, $d^2$, $d/\text{apex}$, $\text{pressure}/\text{vortex}$, …). Optional per-size weights from `feed_df.csv`.
* **Monotonicity.** Post-hoc isotonic regression per configuration preserves the physically expected increase in underflow fraction with particle size.
* **d50 & Uncertainty.** $d_{50}$ is computed from the monotone curve; bootstrap CIs per configuration are reported with explicit censoring if the curve never crosses 0.5 within the observed size range.

## Validation

**GroupKFold** by configuration $(\text{apex\_mm},\text{vortex\_mm},\text{pressure\_bar})$. Reported:

* **Ablations:** Logistic-only; Hybrid (no isotonic); Hybrid (+ isotonic) with GBR / ExtraTrees / HistGB.
* **Metrics:** mean RMSE ± 95% bootstrap CI and median RMSE.

## Outputs (CSV, under `out/`)

* `model_cv_report.csv` — per-fold metrics; `model_cv_summary.csv` — ablation summary (mean±CI and median RMSE).
* `long_dataset.csv`, `long_with_predictions.csv` — cleaned input and point-wise predictions.
* `d50_by_config.csv` — observed $d_{50}$ with CI and `censor` flag, plus predicted $d_{50}$.
* `setpoints_top20_d50_XX.csv` — Top-20 operating points for target $d_{50}^\*=$ XX μm.
* `prob_hit_map_apex_pressure_d50_XX_delta_D.csv` — robust probability-to-hit map $\mathsf P(|d_{50}-d_{50}^\*|\le \Delta)$ over apex×pressure at fixed vortex.
* `best_model.joblib` — serialized best model (hybrid or logistic wrapper); `run_meta.json` — run metadata.

## Quick start

```bash
# install
pip install numpy pandas scikit-learn matplotlib joblib

# run (example)
python hydro_main.py \
  --config_csv data/config_df.csv \
  --feed_csv   data/feed_df.csv \
  --summary_csv data/summary_df.csv \
  --out out \
  --targets 10,12,15 \
  --delta_um 1.0 \
  --run_ablations 1
```
