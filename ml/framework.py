"""
ml/framework.py — MLFramework (tous bugs corrigés)
Bug #1 : choice_algorithm() supprimée
Bug #2 : SimpleImputer dans la pipeline sklearn
Bug #3 : groups passé séparément (plus dans metadata)
Bug #5 : SelectFromModel supprimé
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from copy import deepcopy
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                   PowerTransformer, QuantileTransformer)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (GroupShuffleSplit, GroupKFold,
                                     RandomizedSearchCV, cross_val_score)
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from .sugest import generate_massive_experiments, generate_new_experiments_advanced, suggest_experiments_advanced

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

ALGORITHM_NAMES = {
    "rf":           "Random Forest",
    "xgb":          "XGBoost",
    "ridge":        "Ridge",
    "lasso":        "Lasso",
    "svr":          "SVR",
    "mlp":          "MLP",
    "gradientboost":"Gradient Boosting",
    "krr":          "Kernel Ridge",
    "extratrees":   "Extra Trees",
    "knn":          "KNN",
    "dt":           "Decision Tree",
    "linear":       "Régression linéaire",
    "elasticnet":   "Elastic Net",
}

# ── Fix Bug #1 : configs explicites au lieu de choice_algorithm() ─────────────
RECOMMENDED_CONFIGS = [
    {"algorithm":"rf",           "scaler":"standard", "test_size":0.20},
    {"algorithm":"xgb",          "scaler":"standard", "test_size":0.20},
    {"algorithm":"ridge",        "scaler":"standard", "test_size":0.25},
    {"algorithm":"svr",          "scaler":"standard", "test_size":0.20},
    {"algorithm":"mlp",          "scaler":"standard", "test_size":0.20},
    {"algorithm":"gradientboost","scaler":"robust",   "test_size":0.20},
    {"algorithm":"krr",          "scaler":"standard", "test_size":0.25},
    {"algorithm":"extratrees",   "scaler":"minmax",   "test_size":0.20},
]

DEFAULT_PARAMS = {
    "rf":  {"n_estimators":300,"max_depth":6,"min_samples_leaf":4,
            "min_samples_split":8,"random_state":42},
    "extratrees":{"n_estimators":200,"max_depth":None,"min_samples_leaf":2,"random_state":42},
    "xgb":{"n_estimators":300,"learning_rate":0.03,"max_depth":3,
           "min_child_weight":5,"reg_alpha":2,"reg_lambda":5,
           "subsample":0.7,"colsample_bytree":0.7,"random_state":42},
    "svr": {"C":1.0,"epsilon":0.1,"kernel":"rbf","gamma":"scale"},
    "gradientboost":{"n_estimators":200,"learning_rate":0.05,"max_depth":3,"random_state":42},
    "knn": {"n_neighbors":5,"weights":"distance"},
    "elasticnet":{"alpha":0.1,"l1_ratio":0.5,"max_iter":2000},
    "krr": {"alpha":0.5,"kernel":"rbf"},
    "mlp": {"hidden_layer_sizes":(100,50),"activation":"relu","solver":"adam",
            "alpha":0.001,"learning_rate_init":0.001,"max_iter":1000,
            "random_state":42,"early_stopping":True},
    "linear":{},
    "ridge":{"alpha":1.0},
    "lasso":{"alpha":0.1,"max_iter":2000},
    "dt":  {"max_depth":8,"min_samples_leaf":3,"random_state":42},
}

PARAM_GRIDS = {
    "rf":  {"model__n_estimators":[200,400],"model__max_depth":[4,6,None],
            "model__min_samples_leaf":[2,4],"model__min_samples_split":[5,10]},
    "xgb": {"model__n_estimators":[200,400],"model__max_depth":[2,3],
            "model__learning_rate":[0.02,0.05],"model__subsample":[0.7,0.9],
            "model__min_child_weight":[3,5]},
    "svr": {"model__C":[0.1,1,10],"model__epsilon":[0.05,0.1],"model__gamma":["scale"]},
    "ridge":{"model__alpha":np.logspace(-3,3,30)},
    "lasso":{"model__alpha":np.logspace(-4,1,30)},
    "mlp": {"model__hidden_layer_sizes":[(50,),(100,50),(100,)],
            "model__alpha":[0.0001,0.001,0.01]},
    "krr": {"model__alpha":np.logspace(-3,2,20),"model__kernel":["rbf","linear"]},
    "gradientboost":{"model__n_estimators":[100,200],"model__learning_rate":[0.03,0.05,0.1],
                     "model__max_depth":[2,3]},
    "extratrees":{"model__n_estimators":[100,200],"model__max_depth":[None,6]},
    "dt":  {"model__max_depth":[4,6,8,None],"model__min_samples_leaf":[2,4,6]},
    "knn": {"model__n_neighbors":[3,5,7],"model__weights":["distance"]},
    "linear":None,
    "elasticnet":{"model__alpha":np.logspace(-3,1,20),"model__l1_ratio":[0.2,0.5,0.8]},
}


class MLFramework:

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

    def _make_model(self, algorithm: str, hyperparams: dict = None):
        factory = {
            "rf":RandomForestRegressor,"extratrees":ExtraTreesRegressor,
            "svr":SVR,"krr":KernelRidge,"mlp":MLPRegressor,
            "linear":LinearRegression,"ridge":Ridge,"lasso":Lasso,
            "dt":DecisionTreeRegressor,"gradientboost":GradientBoostingRegressor,
            "knn":KNeighborsRegressor,"elasticnet":ElasticNet,
        }
        if HAS_XGB:
            factory["xgb"] = XGBRegressor
        if algorithm not in factory:
            raise ValueError(f"Algorithme inconnu : {algorithm}")
        params = deepcopy(DEFAULT_PARAMS.get(algorithm, {}))
        if hyperparams:
            params.update(hyperparams)
        return factory[algorithm](**params)

    def _build_preprocessor(self, features: list, scaler_type: str = "standard"):
        """
        Bug #2 : SimpleImputer dans la pipeline — NaN jamais remplis en global.
        """
        scalers = {
            "standard": StandardScaler(),
            "minmax":   MinMaxScaler(),
            "robust":   RobustScaler(),
            "power":    PowerTransformer(method="yeo-johnson"),
            "quantile": QuantileTransformer(output_distribution="normal"),
            "none":     "passthrough",
        }
        scaler = scalers.get(scaler_type, StandardScaler())
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),  # Fix Bug #2
            ("scaler",  scaler),
        ])
        return ColumnTransformer([("num", num_pipe, features)], remainder="drop")

    def train(self, df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
              features: list, algorithm: str = "rf", scaler_type: str = "standard",
              test_size: float = 0.20, cv_folds: int = 5,
              n_iter: int = 30, random_state: int = 42,
              progress_cb=None) -> tuple:
        """
        Bug #3 : groups passé directement, plus stocké dans metadata.
        Bug #5 : SelectFromModel supprimé.
        """
        def log(msg):
            print(msg)
            if progress_cb: progress_cb(msg)

        log(f"▶ {ALGORITHM_NAMES.get(algorithm, algorithm)} | scaler={scaler_type} | test={int(test_size*100)}%")

        # ── GroupShuffleSplit (anti-leakage)
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        groups_train    = groups.iloc[train_idx]

        log(f"  Train : {len(X_train)} | Test : {len(X_test)} | Groupes train : {groups_train.nunique()}")

        # ── Hyperparameter search
        preprocessor = self._build_preprocessor(features, scaler_type)
        param_grid   = PARAM_GRIDS.get(algorithm)
        best_params  = {}

        base_model = self._make_model(algorithm)
        pipeline   = Pipeline([("preprocessor", preprocessor), ("model", base_model)])

        if param_grid and groups_train.nunique() >= 3:
            n_splits = min(cv_folds, groups_train.nunique())
            log(f"  RandomizedSearchCV ({n_iter} iter, {n_splits} folds)…")
            gkf    = GroupKFold(n_splits=n_splits)
            search = RandomizedSearchCV(
                pipeline, param_distributions=param_grid,
                n_iter=n_iter, cv=gkf, scoring="r2",
                n_jobs=-1, random_state=random_state, refit=True,
            )
            search.fit(X_train, y_train, groups=groups_train)
            best_params = {k.replace("model__",""):v for k,v in search.best_params_.items()}
            log(f"  Best CV R² : {search.best_score_:.4f} | Params : {best_params}")
            pipeline = search.best_estimator_
        else:
            log("  Entraînement direct (pas assez de groupes pour CV search)…")
            pipeline.fit(X_train, y_train)

        # ── Prédictions
        y_pred_train = pipeline.predict(X_train)
        y_pred_test  = pipeline.predict(X_test)

        # ── CV score sur X_train
        n_cv = min(cv_folds, groups_train.nunique())
        if n_cv >= 2:
            gkf_cv    = GroupKFold(n_splits=n_cv)
            cv_scores = cross_val_score(pipeline, X_train, y_train,
                                        groups=groups_train, cv=gkf_cv,
                                        scoring="r2", n_jobs=-1)
        else:
            cv_scores = np.array([r2_score(y_train, y_pred_train)])

        log(f"  CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        metrics = {
            "algorithm":       algorithm,
            "algorithm_name":  ALGORITHM_NAMES.get(algorithm, algorithm),
            "scaler":          scaler_type,
            "r2_train":        float(r2_score(y_train, y_pred_train)),
            "r2_test":         float(r2_score(y_test, y_pred_test)),
            "rmse_test":       float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
            "mae_test":        float(mean_absolute_error(y_test, y_pred_test)),
            "cv_r2_mean":      float(cv_scores.mean()),
            "cv_r2_std":       float(cv_scores.std()),
            "overfitting_gap": float(r2_score(y_train, y_pred_train) - r2_score(y_test, y_pred_test)),
            "n_train":         int(len(X_train)),
            "n_test":          int(len(X_test)),
            "best_params":     best_params,
        }

        predictions = {
            "y_train":       y_train.tolist(),
            "y_pred_train":  y_pred_train.tolist(),
            "y_test":        y_test.tolist(),
            "y_pred_test":   y_pred_test.tolist(),
            "diameter_true": np.exp(y_test.values).tolist(),
            "diameter_pred": np.exp(y_pred_test).tolist(),
        }
        
        worst_zones = suggest_experiments_advanced(pipeline, X, df, n_suggestions=30)
        new_exp = generate_massive_experiments(worst_zones)
        

        log(f"  R² train={metrics['r2_train']:.4f} | R² test={metrics['r2_test']:.4f} | RMSE={metrics['rmse_test']:.4f}")
        return pipeline, metrics, predictions

    def save(self, pipeline, metrics: dict, features: list,
             model_name: str = None) -> tuple[str, str, str]:
        if not model_name:
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"{metrics['algorithm']}_{ts}"

        ppath = os.path.join(self.models_dir, f"{model_name}_pipeline.joblib")
        mpath = os.path.join(self.models_dir, f"{model_name}_metadata.json")

        joblib.dump(pipeline, ppath)
        with open(mpath,"w") as f:
            json.dump({"features":features,"metrics":metrics,
                       "created_at":datetime.now().isoformat(),
                       "model_name":model_name}, f, indent=2)

        return model_name, ppath, mpath

    def predict_diameter(self, pipeline, features: list,
                         X_input: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Retourne (diameter_µm, log_diameter)."""
        missing = [f for f in features if f not in X_input.columns]
        for c in missing:
            X_input[c] = np.nan
        log_pred    = pipeline.predict(X_input[features])
        diam_pred   = np.exp(log_pred)
        return diam_pred, log_pred