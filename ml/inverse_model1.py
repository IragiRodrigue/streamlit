"""
ml/inverse_model.py — Dedicated inverse model.

Features (all numerical — NO raw names, NO OHE):
  CON              = polymer concentration (%w/w)
  VOL              = voltage (kV)
  FEE              = flow rate (mL/h)
  DIS              = collector distance (cm)
  Berry            = Berry number ≈ CON × viscosity/1000
  solvent_ratio_1  = fraction solvent 1
  solvent_ratio_2  = fraction solvent 2
  + all physicochemical descriptors from ml/descriptors.py
    (solvent 1 & 2 → 10 cols each; polymer 1 → 16 cols; interaction χ, Ra)

Target: log(diameter_um)
"""

import os, json, joblib, warnings
import numpy as np
import pandas as pd
from copy import deepcopy
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GroupShuffleSplit, GroupKFold,
    RandomizedSearchCV, cross_val_score,
    LeaveOneGroupOut, learning_curve as sk_learning_curve,
)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")
EPS = 1e-9

# ── Descriptor import ─────────────────────────────────────────────────────────
from ml.descriptors import (
    expand_row, get_descriptor_cols,
    get_solvent_descriptors, get_polymer_descriptors,
    compute_chi, compute_ra,
    SOLVENT_COLS, POLYMER_COLS,
)

# ── Feature definition ────────────────────────────────────────────────────────
# Core 5 process features + solvent ratios + all physicochemical descriptors
PROCESS_FEATURES = ["CON", "VOL", "FEE", "DIS", "Berry",
                    "solvent_ratio_1", "solvent_ratio_2"]

DESCRIPTOR_FEATURES = get_descriptor_cols()   # ~80 cols (all numerical)

INVERSE_FEATURES = PROCESS_FEATURES + DESCRIPTOR_FEATURES   # all numerical

FEATURE_LABELS = {
    "CON":            "Concentration (%w/w)",
    "VOL":            "Voltage (kV)",
    "FEE":            "Flow rate (mL/h)",
    "DIS":            "Collector distance (cm)",
    "Berry":          "Berry number",
    "solvent_ratio_1":"Solvent fraction 1",
    "solvent_ratio_2":"Solvent fraction 2",
}

FEATURE_UNITS = {
    "CON": "%w/w", "VOL": "kV", "FEE": "mL/h", "DIS": "cm",
    "Berry": "—", "solvent_ratio_1": "—", "solvent_ratio_2": "—",
}

# ── Berry number ──────────────────────────────────────────────────────────────
def compute_berry(df: pd.DataFrame) -> pd.Series:
    """Be = c·[η]. Approx: CON×visc/1000 if viscosity available, else CON×FEE."""
    con = pd.to_numeric(
        df.get("CON", df.get("polymer_1_ratio_ww",
               df.get("polymer_1_ratioww",
               pd.Series(10.0, index=df.index)))),
        errors="coerce").fillna(10.0)

    visc_col = next(
        (c for c in ["solution_viscosity","viscosity_s1","viscosity_solvent1cp"]
         if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()),
        None)

    fee = pd.to_numeric(
        df.get("FEE", df.get("flow_rate_ml_hr",
               pd.Series(0.5, index=df.index))),
        errors="coerce").fillna(0.5)

    if visc_col:
        visc  = pd.to_numeric(df[visc_col], errors="coerce").fillna(0)
        berry = np.where(visc > 0, con * visc / 1000.0, con * fee)
    else:
        berry = (con * fee).values

    return pd.Series(berry, index=df.index).clip(lower=0)


# ── Build feature vector ──────────────────────────────────────────────────────
def build_inverse_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the full inverse feature matrix.
    Polymer and solvent names are expanded into physicochemical descriptors.
    No raw names remain in the output.
    """
    df = df_raw.copy()

    def get_num(df, *names, default=np.nan):
        for n in names:
            if n in df.columns:
                return pd.to_numeric(df[n], errors="coerce")
        return pd.Series(default, index=df.index)

    out = pd.DataFrame(index=df.index)

    # ── Core process features
    out["CON"]   = get_num(df, "polymer_1_ratio_ww","polymer_1_ratioww","CON", default=10.0)
    out["VOL"]   = get_num(df, "voltage_kv","applied_voltagekv","VOL", default=15.0)
    out["FEE"]   = get_num(df, "flow_rate_ml_hr","syringe_pump_speedmlhr","FEE", default=0.5)
    out["DIS"]   = get_num(df, "distance_cm","collectoer_distancecm","DIS", default=15.0)
    out["Berry"] = compute_berry(df_raw)
    out["solvent_ratio_1"] = get_num(df, "solvent_ratio_1", default=1.0).fillna(1.0)
    out["solvent_ratio_2"] = get_num(df, "solvent_ratio_2", default=0.0).fillna(0.0)

    # ── Physicochemical descriptors (polymer + solvent → numerical vectors)
    desc_rows = df.apply(expand_row, axis=1, result_type="expand")
    out = pd.concat([out, desc_rows.reset_index(drop=True)], axis=1)

    # ── Target
    if "diameter_um" in df.columns:
        out["diameter_um"] = pd.to_numeric(df["diameter_um"], errors="coerce")

    # ── Group key (for anti-leakage split — NOT a model feature)
    def _get_cat(col, fallback="NONE"):
        if col in df.columns:
            return df[col].fillna(fallback).astype(str).str.upper().str.strip()
        return pd.Series(fallback, index=df.index)

    p1 = _get_cat("polymer_1")
    s1 = _get_cat("a_type_of_solvent1", "DMF")
    out["group_key"] = p1 + "|" + s1

    return out


# ── Prepare dataset ───────────────────────────────────────────────────────────
def prepare_inverse_dataset(df_raw: pd.DataFrame):
    """Build → dropna → IsoForest → group filter. Returns df, X, y, groups."""
    df = build_inverse_features(df_raw)

    required = ["CON","VOL","FEE","DIS","Berry","diameter_um"]
    df_clean = df.dropna(subset=required).copy()
    # Fill descriptor NaNs with 0 (missing = property not applicable)
    df_clean = df_clean.fillna(0)

    print(f"[InverseModel] dropna: {len(df_clean)}/{len(df)}")

    if len(df_clean) < 15:
        raise ValueError(
            f"Only {len(df_clean)} valid samples (min 15). "
            "Check that your data has concentration, voltage, flow rate, "
            "distance and diameter."
        )

    # IsoForest on core numeric features only
    iso_cols = [c for c in PROCESS_FEATURES + ["diameter_um"] if c in df_clean.columns]
    if len(df_clean) >= 20:
        iso  = IsolationForest(n_estimators=300, contamination=0.05, random_state=42)
        pred = iso.fit_predict(df_clean[iso_cols].values)
        n_out = int((pred == -1).sum())
        df_clean = df_clean.loc[pred == 1].copy()
        print(f"[InverseModel] IsoForest: -{n_out} → {len(df_clean)}")

    gc    = df_clean["group_key"].value_counts()
    valid = gc[gc >= 5].index
    df_clean = df_clean[df_clean["group_key"].isin(valid)].copy()
    print(f"[InverseModel] Groups: {df_clean['group_key'].nunique()} | n={len(df_clean)}")

    if len(df_clean) < 15:
        raise ValueError(
            f"After group filtering: {len(df_clean)} samples. "
            "Need ≥5 experiments per polymer/solvent combination."
        )

    feature_cols = [f for f in INVERSE_FEATURES if f in df_clean.columns]
    X      = df_clean[feature_cols]
    y      = np.log(df_clean["diameter_um"].clip(lower=EPS))
    groups = df_clean["group_key"]
    return df_clean, X, pd.Series(y, index=df_clean.index, name="log_diameter"), groups


# ── Model ─────────────────────────────────────────────────────────────────────
class InverseMLModel:

    DEFAULT_PARAMS = {
        "rf":           {"n_estimators":500,"max_depth":8,"min_samples_leaf":3,"random_state":42},
        "xgb":          {"n_estimators":400,"learning_rate":0.03,"max_depth":4,
                         "min_child_weight":4,"reg_alpha":1,"reg_lambda":3,
                         "subsample":0.8,"colsample_bytree":0.8,"random_state":42},
        "svr":          {"C":5.0,"epsilon":0.05,"kernel":"rbf","gamma":"scale"},
        "ridge":        {"alpha":1.0},
        "krr":          {"alpha":0.3,"kernel":"rbf"},
        "mlp":          {"hidden_layer_sizes":(128,64,32),"activation":"relu",
                         "solver":"adam","alpha":0.001,"max_iter":2000,
                         "random_state":42,"early_stopping":True},
        "gradientboost":{"n_estimators":300,"learning_rate":0.04,"max_depth":4,"random_state":42},
        "lasso":        {"alpha":0.05,"max_iter":2000},
        "elasticnet":   {"alpha":0.05,"l1_ratio":0.5,"max_iter":2000},
    }

    PARAM_GRIDS = {
        "rf":           {"model__n_estimators":[300,500],"model__max_depth":[6,8,None],
                         "model__min_samples_leaf":[2,3,5]},
        "xgb":          {"model__n_estimators":[300,500],"model__max_depth":[3,4,5],
                         "model__learning_rate":[0.02,0.04],"model__subsample":[0.7,0.9]},
        "svr":          {"model__C":[1,5,10,50],"model__epsilon":[0.02,0.05,0.1],
                         "model__gamma":["scale","auto"]},
        "ridge":        {"model__alpha":np.logspace(-3,3,40)},
        "krr":          {"model__alpha":np.logspace(-3,2,30),"model__kernel":["rbf","linear"]},
        "mlp":          {"model__hidden_layer_sizes":[(64,32),(128,64),(128,64,32)],
                         "model__alpha":[0.0001,0.001,0.01]},
        "gradientboost":{"model__n_estimators":[200,400],"model__learning_rate":[0.02,0.05],
                         "model__max_depth":[3,4,5]},
        "lasso":        {"model__alpha":np.logspace(-4,0,30)},
        "elasticnet":   {"model__alpha":np.logspace(-4,0,20),"model__l1_ratio":[0.2,0.5,0.8]},
    }

    FACTORIES = {
        "rf": RandomForestRegressor, "svr": SVR, "ridge": Ridge,
        "krr": KernelRidge, "mlp": MLPRegressor,
        "gradientboost": GradientBoostingRegressor,
        "lasso": Lasso, "elasticnet": ElasticNet,
    }

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        if HAS_XGB:
            self.FACTORIES["xgb"] = XGBRegressor

    def _build_pipeline(self, algorithm: str, hyperparams: dict = None,
                        scaler_type: str = "standard") -> Pipeline:
        _scalers = {"standard": StandardScaler(),
                    "robust":   RobustScaler(),
                    "minmax":   MinMaxScaler()}
        scaler = _scalers.get(scaler_type, StandardScaler())

        # Single transformer: impute then scale (all features are numerical)
        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  scaler),
        ])

        params = deepcopy(self.DEFAULT_PARAMS.get(algorithm, {}))
        if hyperparams:
            params.update(hyperparams)

        cls   = self.FACTORIES.get(algorithm, RandomForestRegressor)
        model = cls(**params)
        return Pipeline([("preprocessor", preprocessor), ("model", model)])

    # ── Train ─────────────────────────────────────────────────────────────────
    def train(self, X, y, groups, algorithm="rf", scaler_type="standard",
              test_size=0.20, cv_folds=5, n_iter=40,
              random_state=42, progress_cb=None) -> tuple:

        def log(msg):
            print(msg)
            if progress_cb: progress_cb(msg)

        n_desc = len([c for c in X.columns if c in DESCRIPTOR_FEATURES])
        log(f"[InverseModel] {algorithm.upper()} | n={len(X)} | "
            f"{len(PROCESS_FEATURES)} process + {n_desc} physicochemical descriptors")

        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr_i, te_i = next(gss.split(X, y, groups))
        Xtr, Xte = X.iloc[tr_i], X.iloc[te_i]
        ytr, yte = y.iloc[tr_i], y.iloc[te_i]
        gtr      = groups.iloc[tr_i]

        log(f"  Train={len(Xtr)} | Test={len(Xte)} | Groups={gtr.nunique()}")

        pipe  = self._build_pipeline(algorithm, scaler_type=scaler_type)
        pgrid = self.PARAM_GRIDS.get(algorithm)
        best_p = {}

        if pgrid and gtr.nunique() >= 3 and len(Xtr) >= 20:
            n_cv = min(cv_folds, gtr.nunique())
            log(f"  RandomizedSearch ({n_iter} iter, {n_cv} folds)…")
            srch = RandomizedSearchCV(
                pipe, pgrid, n_iter=n_iter,
                cv=GroupKFold(n_splits=n_cv),
                scoring="r2", n_jobs=-1, random_state=random_state, refit=True,
            )
            srch.fit(Xtr, ytr, groups=gtr)
            best_p = {k.replace("model__",""):v for k,v in srch.best_params_.items()}
            pipe   = srch.best_estimator_
            log(f"  Best CV R²={srch.best_score_:.4f} | {best_p}")
        else:
            log("  Direct fit…")
            pipe.fit(Xtr, ytr)

        yp_tr = pipe.predict(Xtr)
        yp_te = pipe.predict(Xte)

        n_cv_f = min(cv_folds, gtr.nunique())
        cv_sc  = (cross_val_score(pipe, Xtr, ytr, groups=gtr,
                                   cv=GroupKFold(n_splits=n_cv_f),
                                   scoring="r2", n_jobs=-1)
                  if n_cv_f >= 2 else np.array([r2_score(ytr, yp_tr)]))

        dt = np.exp(yte.values)
        dp = np.exp(yp_te)

        metrics = {
            "algorithm": algorithm, "scaler": scaler_type,
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "n_groups": int(groups.nunique()),
            "n_features": int(len(X.columns)),
            "n_descriptor_features": n_desc,
            "r2_train": float(r2_score(ytr, yp_tr)),
            "r2_test":  float(r2_score(yte, yp_te)),
            "rmse_test":float(np.sqrt(mean_squared_error(yte, yp_te))),
            "mae_test": float(mean_absolute_error(yte, yp_te)),
            "cv_r2_mean": float(cv_sc.mean()), "cv_r2_std": float(cv_sc.std()),
            "overfitting_gap": float(r2_score(ytr,yp_tr) - r2_score(yte,yp_te)),
            "r2_um":   float(r2_score(dt, dp)),
            "rmse_um": float(np.sqrt(mean_squared_error(dt, dp))),
            "mae_um":  float(mean_absolute_error(dt, dp)),
            "mape_pct":float(np.mean(np.abs((dp-dt)/(dt+EPS))*100)),
            "best_params": best_p,
            "feature_names": list(X.columns),
        }
        preds = {
            "y_train": ytr.tolist(), "y_pred_train": yp_tr.tolist(),
            "y_test":  yte.tolist(), "y_pred_test":  yp_te.tolist(),
            "diameter_true": dt.tolist(), "diameter_pred": dp.tolist(),
            "X_test":  Xte.reset_index(drop=True).to_dict(orient="list"),
            "X_train": Xtr.reset_index(drop=True).to_dict(orient="list"),
        }

        log(f"  R²_train={metrics['r2_train']:.4f} R²_test={metrics['r2_test']:.4f} "
            f"RMSE_µm={metrics['rmse_um']:.4f} MAPE={metrics['mape_pct']:.1f}%")
        return pipe, metrics, preds

    # ── Learning curve ────────────────────────────────────────────────────────
    def learning_curve(self, pipe, X, y, groups, cv_folds=5) -> dict:
        n_cv = min(cv_folds, groups.nunique())
        if n_cv < 2:
            return {}
        try:
            ts, tr_sc, val_sc = sk_learning_curve(
                pipe, X, y,
                train_sizes=np.linspace(0.15, 1.0, 8),
                cv=GroupKFold(n_splits=n_cv),
                groups=groups, scoring="r2", n_jobs=-1,
            )
            return {
                "train_sizes": ts.tolist(),
                "train_mean": tr_sc.mean(axis=1).tolist(),
                "train_std":  tr_sc.std(axis=1).tolist(),
                "val_mean":   val_sc.mean(axis=1).tolist(),
                "val_std":    val_sc.std(axis=1).tolist(),
            }
        except Exception as e:
            print(f"[LC] {e}"); return {}

    # ── Feature importance ────────────────────────────────────────────────────
    def feature_importance(self, pipe, feature_names: list) -> dict:
        """
        Returns importance per feature (already expanded descriptors).
        For RF/GBT/XGB: native importances.
        For linear models: |coef|.
        """
        model = pipe.named_steps.get("model")
        if hasattr(model, "feature_importances_"):
            raw = model.feature_importances_
        elif hasattr(model, "coef_"):
            raw = np.abs(np.atleast_1d(model.coef_))
        else:
            return {f: 0.0 for f in feature_names}

        n   = min(len(raw), len(feature_names))
        tot = raw[:n].sum() + EPS
        return {feature_names[i]: float(raw[i]/tot) for i in range(n)}

    # ── LOPO ─────────────────────────────────────────────────────────────────
    def lopo(self, X, y, groups, algorithm="rf", scaler_type="standard",
             progress_cb=None) -> dict:
        def log(m): print(m); progress_cb(m) if progress_cb else None
        results = []
        for tr_i, te_i in LeaveOneGroupOut().split(X, y, groups):
            g = groups.iloc[te_i].iloc[0]
            log(f"  LOPO {g} n={len(te_i)}")
            try:
                p = self._build_pipeline(algorithm, scaler_type=scaler_type)
                p.fit(X.iloc[tr_i], y.iloc[tr_i])
                yp = p.predict(X.iloc[te_i])
                yt = y.iloc[te_i].values
                dt, dp = np.exp(yt), np.exp(yp)
                mape = float(np.mean(np.abs((dp-dt)/(dt+EPS))*100))
                results.append({
                    "group": g, "n": len(te_i),
                    "r2":   float(r2_score(yt, yp)),
                    "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                    "mape": mape,
                })
            except Exception as e:
                results.append({"group":g, "n":len(te_i), "error":str(e)})
        valid = [r for r in results if "r2" in r]
        return {
            "results":   results,
            "mean_r2":   float(np.mean([r["r2"]  for r in valid])) if valid else None,
            "mean_rmse": float(np.mean([r["rmse"] for r in valid])) if valid else None,
            "mean_mape": float(np.mean([r["mape"] for r in valid])) if valid else None,
        }

    # ── Save / load ───────────────────────────────────────────────────────────
    def save(self, pipe, metrics, name=None):
        if not name:
            name = f"inverse_{metrics['algorithm']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pp = os.path.join(self.models_dir, f"{name}_pipeline.joblib")
        mp = os.path.join(self.models_dir, f"{name}_metadata.json")
        joblib.dump(pipe, pp)
        with open(mp, "w") as f:
            json.dump({
                "model_type": "inverse", "model_name": name,
                "features": metrics.get("feature_names", INVERSE_FEATURES),
                "process_features": PROCESS_FEATURES,
                "descriptor_features": DESCRIPTOR_FEATURES,
                "metrics": metrics,
                "created_at": datetime.now().isoformat(),
                "representation": "physicochemical_descriptors",
            }, f, indent=2)
        return name, pp, mp

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(self, pipe, X_input: pd.DataFrame,
                feature_names: list = None):
        """Forward prediction: features → log(diameter) → diameter (µm)."""
        feat = feature_names or INVERSE_FEATURES
        df   = X_input.copy()
        for c in feat:
            if c not in df.columns:
                df[c] = 0.0
        lp = pipe.predict(df[feat])
        return np.exp(lp), lp

    # ── Inverse optimisation ──────────────────────────────────────────────────
    def find_parameters(self, pipe, target_um: float,
                        feature_names: list,
                        constraints: dict = None,
                        n_solutions: int = 10,
                        fixed_context: dict = None) -> list:
        """
        Given a target diameter, find optimal (CON, VOL, FEE, DIS).
        fixed_context: dict with polymer_1, a_type_of_solvent1, etc.
        Physicochemical descriptors for the context are computed automatically.
        """
        from scipy.optimize import differential_evolution

        ctx = fixed_context or {}
        # Build a template row with fixed context
        template = {
            "polymer_1":          ctx.get("polymer_1",          "PCL"),
            "polymer_2":          ctx.get("polymer_2",          "NONE"),
            "a_type_of_solvent1": ctx.get("a_type_of_solvent1", "DMF"),
            "a_type_of_solvent2": ctx.get("a_type_of_solvent2", "NONE"),
            "solvent_ratio_1":    float(ctx.get("solvent_ratio_1", 1.0)),
            "solvent_ratio_2":    float(ctx.get("solvent_ratio_2", 0.0)),
            "polymer_1_ratioww":  10.0,  # placeholder, overridden in objective
            "applied_voltagekv":  15.0,
            "syringe_pump_speedmlhr": 0.5,
            "collectoer_distancecm":  15.0,
            "solution_viscosity": ctx.get("solution_viscosity", None),
        }

        c = constraints or {}
        bounds = [
            (c.get("CON_min", 3.0),  c.get("CON_max", 25.0)),
            (c.get("VOL_min", 5.0),  c.get("VOL_max", 30.0)),
            (c.get("FEE_min", 0.05), c.get("FEE_max", 3.0)),
            (c.get("DIS_min", 5.0),  c.get("DIS_max", 25.0)),
        ]
        log_t = np.log(target_um + EPS)

        def objective(x):
            con, vol, fee, dis = x
            row = {**template,
                   "polymer_1_ratioww":     con,
                   "polymer_2_ratioww":     0.0,
                   "applied_voltagekv":     vol,
                   "syringe_pump_speedmlhr":fee,
                   "collectoer_distancecm": dis}
            try:
                df_row = build_inverse_features(pd.DataFrame([row]))
                _, lp  = self.predict(pipe, df_row, feature_names)
                return float((lp[0] - log_t) ** 2)
            except Exception:
                return 1e6

        solutions = []
        for seed in range(n_solutions):
            try:
                res = differential_evolution(
                    objective, bounds, maxiter=300, popsize=18,
                    tol=1e-9, seed=seed + 42,
                    mutation=(0.5, 1.5), recombination=0.9,
                    polish=True, workers=1,
                )
                con, vol, fee, dis = res.x
                berry = con * fee   # proxy for display
                row   = {**template,
                         "polymer_1_ratioww":     con,
                         "polymer_2_ratioww":     0.0,
                         "applied_voltagekv":     vol,
                         "syringe_pump_speedmlhr":fee,
                         "collectoer_distancecm": dis}
                df_row = build_inverse_features(pd.DataFrame([row]))
                dp, _  = self.predict(pipe, df_row, feature_names)
                d      = float(dp[0])
                err    = abs(d - target_um)
                solutions.append({
                    "rank": seed+1,
                    "polymer_1": ctx.get("polymer_1","PCL"),
                    "solvent_1": ctx.get("a_type_of_solvent1","DMF"),
                    "CON": round(con, 2), "VOL": round(vol, 2),
                    "FEE": round(fee, 3), "DIS": round(dis, 1),
                    "Berry": round(berry, 4),
                    "diameter_pred": round(d, 4),
                    "target": round(target_um, 4),
                    "error_um":  round(err, 4),
                    "error_pct": round(err/target_um*100, 2),
                    "converged": bool(res.success),
                })
            except Exception as e:
                print(f"Seed {seed}: {e}")

        solutions.sort(key=lambda s: s["error_um"])
        for i, s in enumerate(solutions):
            s["rank"] = i + 1
        return solutions