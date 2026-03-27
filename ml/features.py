"""
ml/features.py — Forward model feature engineering.

ALL polymer and solvent representations use physicochemical descriptors
from ml/descriptors.py. No raw names, no OHE, no label encoding.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from ml.descriptors import (
    expand_dataframe, polymer_features ,ALL_FEATURES, target
)

EPS = 1e-9


# ── Physicochemical descriptor features (replacing HSP_MAP + OHE) ────────────
DESCRIPTOR_FEATURES = polymer_features 

# Combined feature list
FEATURES = ALL_FEATURES


def _clean_num(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    1. Expand polymer/solvent names → physicochemical descriptors
    2. Compute process-derived features
    3. Replace inf → NaN  (SimpleImputer handles NaN downstream)
    """
    df = df_raw.copy()

    # ── 1. Physicochemical descriptors (replaces OHE entirely) ──────────────
    df = expand_dataframe(df)

    # ── 2. Fill categoricals used only for group_key (not for features) ─────
    for col in ["a_type_of_solvent1","a_type_of_solvent2","polymer_2","polymer_1"]:
        if col in df.columns:
            df[col] = df[col].fillna("NONE").astype(str).str.upper().str.strip()
        else:
            df[col] = "NONE"

    for col in ["solvent_ratio_1","solvent_ratio_2"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0.0

    # ── 3. Process numerics ──────────────────────────────────────────────────
    for src, dst in [
        ("applied_voltagekv",    "voltage"),
        ("collectoer_distancecm","distance"),
        ("syringe_pump_speedmlhr","flow"),
        ("polymer_1_ratioww",    "poly1_ratio"),
        ("polymer_2_ratioww",    "poly2_ratio"),
    ]:
        if src in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce")
        else:
            df[dst] = np.nan

    for col in ["solution_viscosity","solution_conductivity","solution_surface_tension"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    
    solvent_total = df["solvent_ratio_1"] + df["solvent_ratio_2"] + EPS
    polymer_total = df["polymer_1_ratioww"] + df["polymer_2_ratioww"] + EPS
    
    
    df["CON"]  = polymer_total / solvent_total
    df['DIM']  = df['diameter_um']
    df["DIS"]  = df["collectoer_distancecm"]
    df["VOL"]  = df["applied_voltagekv"]
    df['FEE']  = df["syringe_pump_speedmlhr"]

    # ── 5. Group key (uses names, not for modeling) ──────────────────────────
    df["group_key"] = (
        df["polymer_1"].astype(str) + "|"
        + df["polymer_2"].astype(str) + "|"
        + df["a_type_of_solvent1"].astype(str) + "|"
        + df["a_type_of_solvent2"].astype(str)
    )

    # ── 6. Replace inf → NaN ────────────────────────────────────────────────
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def preprocess_for_training(df_raw: pd.DataFrame, contamination: float = 0.02):
    """
    Full pipeline for training data:
    build_features → log-target → dropna → IsoForest → group filter
    Returns: df_clean, X, y, groups, feature_names
    """
    df = build_features(df_raw)



    # Available features (only columns that exist)
    available = [f for f in FEATURES if f in df.columns]

    # Drop rows with missing target or all-NaN features
    df_clean = df.dropna(subset=["diameter_um"]).copy()
    print(f"[Availabe features] {available} | after dropna target: {len(df_clean)} samples")
    if len(df_clean) < 15:
        raise ValueError(
            f"Only {len(df_clean)} valid samples (min 15). "
            "Check that your data has diameter_um, voltage, flow rate and distance."
        )

    # IsoForest on numeric process features (not all ~80 descriptor cols)
    iso_cols = [c for c in ALL_FEATURES + [target] if c in df_clean.columns]
    df_iso   = df_clean[iso_cols].fillna(0)

    if len(df_clean) >= 20:
        iso  = IsolationForest(n_estimators=300, contamination=contamination,
                               random_state=42)
        pred = iso.fit_predict(df_iso.values)
        n_out = int((pred == -1).sum())
        df_clean = df_clean.loc[pred == 1].copy()
        print(f"[Features] IsoForest: -{n_out} outliers → {len(df_clean)} remaining")

    # Group filter: minimum 5 samples per group
    gc    = df_clean["group_key"].value_counts()
    valid = gc[gc >= 5].index
    df_clean = df_clean[df_clean["group_key"].isin(valid)].copy()
    print(f"[Features] Groups: {df_clean['group_key'].nunique()} | n={len(df_clean)}")

    if len(df_clean) < 15:
        raise ValueError(
            f"After group filtering: only {len(df_clean)} samples. "
            "Need at least 5 experiments per polymer/solvent combination."
        )

    # Final feature list (only present columns)
    feature_names = [f for f in available if f in df_clean.columns]
    X      = df_clean[feature_names]
    y      = df_clean["DIM"]
    groups = df_clean["group_key"]
    
    print(f"[Features] Final: {len(feature_names)} features | {len(df_clean)} samples | {groups.nunique()} groups")

    return df_clean, X, pd.Series(y, index=df_clean.index, name="DIM"), \
           groups, feature_names


def build_prediction_input(params: dict) -> pd.DataFrame:
    """
    Build a feature vector for ONE prediction from raw parameter dict.
    Maps DB column names (voltage_kv) → internal names (applied_voltagekv).
    Expands physicochemical descriptors.
    Same pipeline as build_features — guarantees train/inference consistency.
    """
    col_map = {
        "voltage_kv":        "applied_voltagekv",
        "distance_cm":       "collectoer_distancecm",
        "flow_rate_ml_hr":   "syringe_pump_speedmlhr",
        "polymer_1_ratio_ww":"polymer_1_ratioww",
        "polymer_2_ratio_ww":"polymer_2_ratioww",
        "solvent_1":         "a_type_of_solvent1",
        "solvent_2":         "a_type_of_solvent2",
    }
    
    row = {col_map.get(k, k): v for k, v in params.items()}
    df  = pd.DataFrame([row])
    return build_features(df)