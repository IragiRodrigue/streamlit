"""
db.py — Gestion SQLite locale pour l'app ElectroSpin Lab.
Stocke : expériences, prédictions, registry des modèles.
"""
import sqlite3
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(BASE_DIR, "data", "lab_data.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Options UI ───────────────────────────────────────────────────────────────
POLYMER_OPTIONS = [
    "PCL","PLA","PLGA","PVA","PAN","PVDF","GL","PVP","PEO",
    "PMMA","Collagen","Chitosan","Nylon","PEEK","PU","Autre"
]
SOLVENT_OPTIONS = [
    "DMF","HFIP","CHF","DCM","DMC","FA","TFE","GAA","AA",
    "THF","AE","MT","DMSO","DMK","LA","NONE","Autre"
]


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    con = get_connection()
    cur = con.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at               TEXT DEFAULT (datetime('now')),
            sample_id                TEXT,
            operator                 TEXT,
            notes                    TEXT,

            polymer_1                TEXT,
            polymer_2                TEXT DEFAULT 'NONE',
            polymer_1_ratio_ww       REAL,
            polymer_2_ratio_ww       REAL DEFAULT 0,

            solvent_1                TEXT,
            solvent_2                TEXT DEFAULT 'NONE',
            solvent_ratio_1          REAL DEFAULT 1.0,
            solvent_ratio_2          REAL DEFAULT 0.0,

            voltage_kv               REAL,
            distance_cm              REAL,
            flow_rate_ml_hr          REAL,
            temperature              REAL DEFAULT 25.0,
            humidity                 REAL DEFAULT 40.0,

            solution_viscosity       REAL,
            solution_conductivity    REAL,
            solution_surface_tension REAL,

            surface_tension_s1       REAL,
            surface_tension_s2       REAL,
            dielectric_s1            REAL,
            dielectric_s2            REAL,
            viscosity_s1             REAL,
            viscosity_s2             REAL,

            diameter_um              REAL,
            bead                     INTEGER DEFAULT 0,
            source                   TEXT DEFAULT 'manual'
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT DEFAULT (datetime('now')),
            model_name      TEXT,
            input_params    TEXT,
            predicted_um    REAL,
            operator        TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS models_registry (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            registered_at   TEXT DEFAULT (datetime('now')),
            name            TEXT UNIQUE,
            pipeline_path   TEXT,
            metadata_path   TEXT,
            algorithm       TEXT,
            scaler          TEXT,
            r2_train        REAL,
            r2_test         REAL,
            rmse_test       REAL,
            mae_test        REAL,
            cv_r2_mean      REAL,
            cv_r2_std       REAL,
            overfitting_gap REAL,
            n_train         INTEGER,
            n_test          INTEGER,
            features_json   TEXT,
            best_params     TEXT,
            is_active       INTEGER DEFAULT 0,
            notes           TEXT
        )
    """)

    con.commit()
    con.close()


# ── Auto-sample ID ────────────────────────────────────────────────────────────
def next_sample_id() -> str:
    con = get_connection()
    row = con.execute(
        "SELECT sample_id FROM experiments ORDER BY id DESC LIMIT 1"
    ).fetchone()
    con.close()
    if row and row[0]:
        import re
        m = re.search(r"(\d+)", row[0])
        n = int(m.group(1)) + 1 if m else 1
    else:
        n = 1
    return f"EXP_{n:03d}_A"


# ── Experiments ───────────────────────────────────────────────────────────────
def insert_experiment(data: dict) -> str:
    sid = next_sample_id()
    data["sample_id"] = sid
    data["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    con = get_connection()
    cols = ", ".join(data.keys())
    ph   = ", ".join(["?" for _ in data])
    con.execute(f"INSERT INTO experiments ({cols}) VALUES ({ph})", list(data.values()))
    con.commit()
    con.close()
    return sid


def get_all_experiments() -> pd.DataFrame:
    con = get_connection()
    df = pd.read_sql("SELECT * FROM experiments ORDER BY id DESC", con)
    con.close()
    return df


def get_experiment_count() -> int:
    con = get_connection()
    n = con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
    con.close()
    return n


def delete_experiment(exp_id: int):
    con = get_connection()
    con.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
    con.commit()
    con.close()


def update_experiment(exp_id: int, data: dict):
    con = get_connection()
    sets = ", ".join([f"{k} = ?" for k in data.keys()])
    con.execute(f"UPDATE experiments SET {sets} WHERE id = ?",
                list(data.values()) + [exp_id])
    con.commit()
    con.close()


def bulk_insert_from_df(df: pd.DataFrame) -> int:
    """
    Import depuis un CSV normalisé (colonnes déjà renommées par le processor).
    Mappe les noms de colonnes du processor vers ceux de la DB.
    """
    col_map = {
        "polymer_1":               "polymer_1",
        "polymer_2":               "polymer_2",
        "polymer_1_ratioww":       "polymer_1_ratio_ww",
        "polymer_2_ratioww":       "polymer_2_ratio_ww",
        "a_type_of_solvent1":      "solvent_1",
        "a_type_of_solvent2":      "solvent_2",
        "solvent_ratio_1":         "solvent_ratio_1",
        "solvent_ratio_2":         "solvent_ratio_2",
        "applied_voltagekv":       "voltage_kv",
        "collectoer_distancecm":   "distance_cm",
        "syringe_pump_speedmlhr":  "flow_rate_ml_hr",
        "diameter_um":             "diameter_um",
        "bead":                    "bead",
        "temperature":             "temperature",
        "humidity":                "humidity",
        "solution_viscosity":      "solution_viscosity",
        "solution_conductivity":   "solution_conductivity",
        "solution_surface_tension":"solution_surface_tension",
        "surface_tension_solvent1mnm": "surface_tension_s1",
        "surface_tension_solvent2":    "surface_tension_s2",
        "dielectric_constant_solvent1":"dielectric_s1",
        "dielectric_constant_solvent2":"dielectric_s2",
        "viscosity_solvent1cp":    "viscosity_s1",
        "viscosity_solvent2":      "viscosity_s2",
    }
    df_mapped = df.rename(columns=col_map)
    valid_cols = [c for c in df_mapped.columns if c in [
        "polymer_1","polymer_2","polymer_1_ratio_ww","polymer_2_ratio_ww",
        "solvent_1","solvent_2","solvent_ratio_1","solvent_ratio_2",
        "voltage_kv","distance_cm","flow_rate_ml_hr","diameter_um","bead",
        "temperature","humidity","solution_viscosity","solution_conductivity",
        "solution_surface_tension","surface_tension_s1","surface_tension_s2",
        "dielectric_s1","dielectric_s2","viscosity_s1","viscosity_s2",
    ]]
    df_mapped = df_mapped[valid_cols].copy()
    df_mapped["source"] = "import"
    df_mapped["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Générer des sample_ids séquentiels
    start_n = get_experiment_count() + 1
    df_mapped["sample_id"] = [f"EXP_{start_n+i:03d}_A" for i in range(len(df_mapped))]

    con = get_connection()
    df_mapped.to_sql("experiments", con, if_exists="append", index=False)
    con.commit()
    con.close()
    return len(df_mapped)


def experiments_to_ml_df() -> pd.DataFrame:
    """
    Retourne le dataset dans le format attendu par ml/features.py (noms originaux).
    """
    df = get_all_experiments()
    if df.empty:
        return df
    col_map_inv = {
        "polymer_1":               "polymer_1",
        "polymer_2":               "polymer_2",
        "polymer_1_ratio_ww":      "polymer_1_ratioww",
        "polymer_2_ratio_ww":      "polymer_2_ratioww",
        "solvent_1":               "a_type_of_solvent1",
        "solvent_2":               "a_type_of_solvent2",
        "solvent_ratio_1":         "solvent_ratio_1",
        "solvent_ratio_2":         "solvent_ratio_2",
        "voltage_kv":              "applied_voltagekv",
        "distance_cm":             "collectoer_distancecm",
        "flow_rate_ml_hr":         "syringe_pump_speedmlhr",
        "diameter_um":             "diameter_um",
        "bead":                    "bead",
        "temperature":             "temperature",
        "humidity":                "humidity",
        "solution_viscosity":      "solution_viscosity",
        "solution_conductivity":   "solution_conductivity",
        "solution_surface_tension":"solution_surface_tension",
        "surface_tension_s1":      "surface_tension_solvent1mnm",
        "surface_tension_s2":      "surface_tension_solvent2",
        "dielectric_s1":           "dielectric_constant_solvent1",
        "dielectric_s2":           "dielectric_constant_solvent2",
        "viscosity_s1":            "viscosity_solvent1cp",
        "viscosity_s2":            "viscosity_solvent2",
    }
    return df.rename(columns=col_map_inv)


# ── Predictions log ───────────────────────────────────────────────────────────
def log_prediction(model_name: str, input_params: dict, predicted_um: float,
                   operator: str = None):
    con = get_connection()
    con.execute(
        "INSERT INTO predictions_log (model_name, input_params, predicted_um, operator) VALUES (?,?,?,?)",
        (model_name, json.dumps(input_params, default=str), predicted_um, operator)
    )
    con.commit()
    con.close()


def get_predictions_log() -> pd.DataFrame:
    con = get_connection()
    df = pd.read_sql("SELECT * FROM predictions_log ORDER BY id DESC", con)
    con.close()
    return df


# ── Models registry ───────────────────────────────────────────────────────────
def register_model(name: str, pipeline_path: str, metadata_path: str,
                   metrics: dict, features: list):
    con = get_connection()
    con.execute("""
        INSERT OR REPLACE INTO models_registry
            (name, pipeline_path, metadata_path, algorithm, scaler,
             r2_train, r2_test, rmse_test, mae_test,
             cv_r2_mean, cv_r2_std, overfitting_gap,
             n_train, n_test, features_json, best_params)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        name, pipeline_path, metadata_path,
        metrics.get("algorithm",""),  metrics.get("scaler",""),
        metrics.get("r2_train"),      metrics.get("r2_test"),
        metrics.get("rmse_test"),     metrics.get("mae_test"),
        metrics.get("cv_r2_mean"),    metrics.get("cv_r2_std"),
        metrics.get("overfitting_gap"),
        metrics.get("n_train"),       metrics.get("n_test"),
        json.dumps(features),
        json.dumps(metrics.get("best_params", {})),
    ))
    con.commit()
    con.close()



def get_model_list() -> list:
    con = get_connection()
    con.row_factory = sqlite3.Row

    rows = con.execute(
        "SELECT * FROM models_registry ORDER BY registered_at DESC"
    ).fetchall()

    con.close()

    return [dict(r) for r in rows]


def set_active_model(name: str):
    con = get_connection()
    con.execute("UPDATE models_registry SET is_active = 0")
    con.execute("UPDATE models_registry SET is_active = 1 WHERE name = ?", (name,))
    con.commit()
    con.close()


def get_active_model_record() -> dict | None:
    con = get_connection()

    row = con.execute(
        "SELECT * FROM models_registry WHERE is_active = 1 LIMIT 1"
    ).fetchone()

    if row is None:
        con.close()
        return None

    cols = [d[1] for d in con.execute("PRAGMA table_info(models_registry)").fetchall()]

    con.close()
    return dict(zip(cols, row))


def load_active_pipeline():
    """Charge le pipeline joblib + features du modèle actif."""
    import joblib
    rec = get_active_model_record()
    if rec is None:
        return None, None, None
    try:
        pipeline = joblib.load(rec["pipeline_path"])
        features = json.loads(rec["features_json"]) if rec["features_json"] else []
        return pipeline, features, rec
    except Exception as e:
        return None, None, None