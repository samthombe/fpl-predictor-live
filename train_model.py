# train_model.py -- LightGBM mean + q10/q90 on aligned 19 features
# FIX: position trained as NUMERIC (int 1-4), not categorical.
#      This matches predictor.py, which feeds position as int,
#      eliminating "categorical_feature do not match" at predict time.
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "training_set.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "position", "gw", "is_home", "fdr",
    "form_1", "form_3", "form_5", "ppg_lag",
    "xg_lag1", "xa_lag1", "def_actions_sum_lag1",
    "minutes_lag1", "starts_lag1", "goals_lag1", "assists_lag1",
    "bonus_lag1", "clean_sheets_lag1",
    "price_lag1", "sel_lag1",
]


def log(m):
    print(m, flush=True)


def prepare(df):
    d = df.copy()
    d["position"] = pd.to_numeric(d.get("position"), errors="coerce").fillna(0).astype(int)
    for c in FEATURE_COLS:
        if c not in d.columns:
            d[c] = np.nan
        if c != "position":
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["y"])
    X = d[FEATURE_COLS].copy()
    y = d["y"].astype(float)
    return X, y, d


def main():
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Training set not found: {DATA_CSV}")
    df = pd.read_csv(DATA_CSV)
    log(f"Loaded {len(df):,} rows from {DATA_CSV.name}")
    X, y, d = prepare(df)
    log(f"Features: {len(FEATURE_COLS)} | rows after clean: {len(X):,}")

    seasons = sorted(d["season"].unique())
    if len(seasons) >= 2:
        mask_tr = (d["season"] != seasons[-1]).to_numpy()
        X_tr, y_tr = X[mask_tr], y[mask_tr]
        X_va, y_va = X[~mask_tr], y[~mask_tr]
        log(f"Validation season: {seasons[-1]}")
    else:
        from sklearn.model_selection import train_test_split
        i_tr, i_va = train_test_split(np.arange(len(d)), test_size=0.2, random_state=7)
        X_tr, y_tr = X.iloc[i_tr], y.iloc[i_tr]
        X_va, y_va = X.iloc[i_va], y.iloc[i_va]
        log("Single season detected; using random 80/20 split.")
    log(f"Train {len(X_tr):,} / Val {len(X_va):,}")

    base = dict(learning_rate=0.05, num_leaves=63, min_child_samples=50,
                feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                verbose=-1, n_jobs=2)

    models = {}
    for tag, obj, alpha in [("mean", "regression", None),
                            ("q10", "quantile", 0.1),
                            ("q90", "quantile", 0.9)]:
        params = dict(base)
        params["objective"] = obj
        if alpha is not None:
            params["alpha"] = alpha
        tr_set = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        va_set = lgb.Dataset(X_va, label=y_va, reference=tr_set, free_raw_data=False)
        m = lgb.train(params, tr_set, num_boost_round=600, valid_sets=[va_set],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
        models[tag] = m
        log(f"  {tag}: best_iter={m.best_iteration}")

    pred = models["mean"].predict(X_va)
    y_va_arr = y_va.to_numpy()
    mae = float(np.mean(np.abs(pred - y_va_arr)))
    lo = models["q10"].predict(X_va)
    hi = models["q90"].predict(X_va)
    cov = float(np.mean((y_va_arr >= lo) & (y_va_arr <= hi)))
    log(f"VAL MAE={mae:.3f} | interval coverage={cov:.1%} (target ~80%)")

    out_path = MODEL_DIR / "lgb_quantiles.pkl"
    joblib.dump({"mean": models["mean"], "q10": models["q10"], "q90": models["q90"]},
                out_path)
    log(f"Saved {out_path}")


if __name__ == "__main__":
    main()