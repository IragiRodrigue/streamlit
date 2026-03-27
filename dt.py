
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.kernel_ridge import KernelRidge

from skopt import gp_minimize
from skopt.space import Real
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import VotingRegressor
from xgboost import XGBRegressor

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_DIR = "figures/inverse_design"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUMERIC_FEATURES = [
    "CON", "VOL", "FEE", "DIS",
    "solvent_ratio_1", "solvent_ratio_2"
]

CATEGORICAL_FEATURES = [
    "a_type_of_solvent1", "a_type_of_solvent2",
    "polymer_1", "polymer_2"
]

TARGET = "diameter_um"

# 🎨 PALETTE (IMPROVED)
PALETTE = {
    'primary':   '#1B4F8A',
    'secondary': '#E8A838',
    'accent':    '#2E8B57',
    'danger':    '#C0392B',
    'grid':      '#DDE3EC',
    'text':      '#1A1A2E',
    'muted':     '#6B7280',
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": PALETTE["text"],
})


VALID_SOLVENTS = [
    "CHF", "HFIP", "FA", 'AA', 'AE', 'MT', 'DMF', 'DCM', 'THF', 'TFE', 'DMK', 'DMSO',
    'DMC'
]

solvents = VALID_SOLVENTS
polymers = ["PCL", "GL"]
polymers_2 = ["PCL", "GL", "NONE"]



# ─────────────────────────────────────────────
# 1. MODEL
# ─────────────────────────────────────────────
def build_model():

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
    ])

    krr = KernelRidge(alpha=0.5, kernel="rbf")

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )

    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    ensemble = VotingRegressor([
        ("krr", krr),
        ("rf", rf),
        ("xgb", xgb)
    ])
    
    

    return Pipeline([
        ("prep", pre),
        ("model", ensemble)
    ])


# ─────────────────────────────────────────────
# DATA CLEANING (IMPORTANT 🔥)
# ─────────────────────────────────────────────
def build_inverse_features(df_raw: pd.DataFrame) -> pd.DataFrame:

    df = df_raw.copy()

    def get_num(*cols, default=np.nan):
        for c in cols:
            if c in df:
                return pd.to_numeric(df[c], errors="coerce")
        return pd.Series(default, index=df.index)

    def get_cat(*cols, default="NONE"):
        for c in cols:
            if c in df:
                return df[c].fillna(default).astype(str).str.upper().str.strip()
        return pd.Series(default, index=df.index)

    out = pd.DataFrame(index=df.index)

    out["CON"] = get_num("polymer_1_ratio_ww", "CON", default=10.0)
    out["VOL"] = get_num("voltage_kv", "VOL", default=15.0)
    out["FEE"] = get_num("flow_rate_ml_hr", "FEE", default=0.5)
    out["DIS"] = get_num("distance_cm", "DIS", default=15.0)

    out["solvent_ratio_1"] = get_num("solvent_ratio_1", default=1.0).fillna(1.0)
    out["solvent_ratio_2"] = get_num("solvent_ratio_2", default=0.0).fillna(0.0)

    # 🔥 NORMALISATION (important physiquement)
    total = out["solvent_ratio_1"] + out["solvent_ratio_2"]
    total = total.replace(0, 1)
    out["solvent_ratio_1"] /= total
    out["solvent_ratio_2"] /= total

    out["a_type_of_solvent1"] = get_cat("a_type_of_solvent1", "solvent_1")
    out["a_type_of_solvent2"] = get_cat("a_type_of_solvent2", "solvent_2")
    out["polymer_1"] = get_cat("polymer_1")
    out["polymer_2"] = get_cat("polymer_2")

    out[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    return out.dropna()


# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train(df):

    df = build_inverse_features(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    print("\n📊 DIAMETER DISTRIBUTION")
    print(df[TARGET].describe())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    

    pipe = build_model()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)

    print("R2:", r2_score(y_test, preds))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, preds)))

    joblib.dump(pipe, f"{OUTPUT_DIR}/forward_model.joblib")

    return pipe, X_test, y_test, preds


# ─────────────────────────────────────────────
# 2. RANDOM SEARCH (AMÉLIORÉ)
# ─────────────────────────────────────────────
def generate_candidates(n=5000):

    ratio1 = np.random.uniform(0, 1, n)

    df = pd.DataFrame({
        "CON": np.random.uniform(0.1, 5, n),
        "VOL": np.random.uniform(1, 10, n),
        "FEE": np.random.uniform(0, 5, n),
        "DIS": np.random.uniform(1, 10, n),
        "solvent_ratio_1": ratio1,
        "solvent_ratio_2": 1 - ratio1,
    })

    df["a_type_of_solvent1"] = np.random.choice(VALID_SOLVENTS, n)
    df["a_type_of_solvent2"] = np.random.choice(VALID_SOLVENTS, n)
    df["polymer_1"] = np.random.choice(polymers, n)
    df["polymer_2"] = np.random.choice(polymers_2, n)

    return df


def inverse_search(model, target):

    df = generate_candidates(10000)
    preds = model.predict(df)

    df["pred"] = preds
    df["error"] = np.abs(preds - target)

    return df.sort_values("error").head(15)


def check_target_feasibility(model, target):

    df = generate_candidates(5000)
    preds = model.predict(df)

    print("\n📊 TARGET FEASIBILITY")
    print("Min possible:", preds.min())
    print("Max possible:", preds.max())

    if target < preds.min() or target > preds.max():
        print("⚠️ TARGET OUT OF RANGE → impossible à atteindre")
    else:
        print("✅ Target atteignable")
        
        
# ─────────────────────────────────────────────
# 3. BAYESIAN (BOOSTÉ 🔥)
# ─────────────────────────────────────────────
def bayesian_inverse(model, target):

    def objective(x):

        sample = pd.DataFrame([{
            "CON": x[0],
            "VOL": x[1],
            "FEE": x[2],
            "DIS": x[3],
            "solvent_ratio_1": x[4],
            "solvent_ratio_2": 1 - x[4],
            "a_type_of_solvent1": np.random.choice(solvents),
            "a_type_of_solvent2": np.random.choice(solvents),
            "polymer_1": np.random.choice(polymers),
            "polymer_2": np.random.choice(polymers_2),
        }])

        pred = model.predict(sample)[0]
        return (pred - target) ** 2

    space = [
        Real(0.1, 5),
        Real(1, 10),
        Real(0, 5),
        Real(1, 10),
        Real(0, 1),
    ]

    

    result = gp_minimize(
        objective,
        space,
        n_calls=50,
        n_initial_points=10,
        random_state=42
    )

    return result.x, np.sqrt(result.fun)


# ─────────────────────────────────────────────
# 4. VISUALIZATION (UPGRADED 🔥)
# ─────────────────────────────────────────────
def plot_forward_results(y_test, preds):

    fig, ax = plt.subplots(figsize=(6,6))

    ax.scatter(y_test, preds,
               color=PALETTE["primary"],
               alpha=0.7)

    mn, mx = min(y_test), max(y_test)

    ax.plot([mn, mx], [mn, mx],
            "--", color=PALETTE["danger"])

    ax.set_title("Forward Model Accuracy")
    ax.set_xlabel("True Diameter")
    ax.set_ylabel("Predicted Diameter")

    plt.savefig(f"{OUTPUT_DIR}/01_forward.png")
    plt.close()


from mpl_toolkits.mplot3d import Axes3D

def plot_3d_landscape(model, target):

    df = generate_candidates(2000)
    preds = model.predict(df)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(
        df["CON"],
        df["VOL"],
        preds,
        c=np.abs(preds - target),
        cmap="viridis",
        alpha=0.7
    )

    ax.set_xlabel("CON")
    ax.set_ylabel("VOL")
    ax.set_zlabel("Predicted Diameter")

    ax.set_title("3D Inverse Landscape")

    plt.savefig(f"{OUTPUT_DIR}/04_3d.png")
    plt.close()
    
    
def plot_inverse_landscape(model, target):

    df = generate_candidates(3000)
    preds = model.predict(df)

    fig, ax = plt.subplots(figsize=(7,5))

    sc = ax.scatter(
        df["CON"], df["VOL"],
        c=np.abs(preds - target),
        cmap="viridis",
        alpha=0.7
    )

    plt.colorbar(sc, label="Error")

    ax.set_title(f"Inverse Landscape (target={target})")

    plt.savefig(f"{OUTPUT_DIR}/02_landscape.png")
    plt.close()


def plot_multiple_solutions(df_best):

    fig, ax = plt.subplots(figsize=(7,5))

    ax.scatter(df_best["CON"], df_best["VOL"],
               color=PALETTE["accent"], s=90)

    for _, row in df_best.iterrows():
        ax.text(row["CON"], row["VOL"], f"{row['pred']:.2f}")

    ax.set_title("Multiple Valid Solutions")

    plt.savefig(f"{OUTPUT_DIR}/03_solutions.png")
    plt.close()


def plot_3d_surface(model):

    x = np.linspace(0.1, 5, 40)
    y = np.linspace(1, 10, 40)

    Xg, Yg = np.meshgrid(x, y)

    Z = []

    for i in range(len(x)):
        row = []
        for j in range(len(y)):

            sample = pd.DataFrame([{
                "CON": Xg[i,j],
                "VOL": Yg[i,j],
                "FEE": 1.0,
                "DIS": 5.0,
                "solvent_ratio_1": 0.5,
                "solvent_ratio_2": 0.5,
                "a_type_of_solvent1": "DMF",
                "a_type_of_solvent2": "THF",
                "polymer_1": "PCL",
                "polymer_2": "GL",
            }])

            row.append(model.predict(sample)[0])

        Z.append(row)

    Z = np.array(Z)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(Xg, Yg, Z, cmap='viridis')

    ax.set_xlabel("CON")
    ax.set_ylabel("VOL")
    ax.set_zlabel("Diameter")

    plt.savefig(f"{OUTPUT_DIR}/04_3D_surface.png")
    plt.close()
    
def plot_3d_solutions(df_best):

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(
        df_best["CON"],
        df_best["VOL"],
        df_best["FEE"],
        c=df_best["pred"],
        cmap="viridis",
        s=80
    )

    plt.colorbar(sc, label="Diameter")

    ax.set_xlabel("CON")
    ax.set_ylabel("VOL")
    ax.set_zlabel("FEE")

    ax.set_title("Inverse Solutions Space")

    plt.savefig(f"{OUTPUT_DIR}/05_3d_solutions.png")
    plt.close()

from sklearn.cluster import KMeans
# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_pipeline(df, target=0.8):

    print("\n🚀 TRAINING FORWARD MODEL")
    model, X_test, y_test, preds = train(df)

    print("\n🔍 RANDOM INVERSE SEARCH")
    best = inverse_search(model, target)
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    best["cluster"] = kmeans.fit_predict(best[NUMERIC_FEATURES])
    
    print(best.head())
    print(best[["CON","VOL","FEE","DIS", "solvent_ratio_1", "solvent_ratio_2", "a_type_of_solvent1", "a_type_of_solvent2", "polymer_1", "polymer_2", "pred"]])

    
    # print clusters    print("\n📊 CLUSTER ANALYSIS")
    for cluster in best["cluster"].unique():
        cluster_data = best[best["cluster"] == cluster]
        print(f"\nCluster {cluster} (n={len(cluster_data)})")
        print(cluster_data[["CON","VOL","FEE","DIS", "solvent_ratio_1", "solvent_ratio_2", "a_type_of_solvent1", "a_type_of_solvent2", "polymer_1", "polymer_2", "pred"]]) 
        
    print("\n🚀 BAYESIAN OPTIMIZATION")
    params, error = bayesian_inverse(model, target)

    print("Best params:", params)
    print("Error:", error)

    print("\n📊 GENERATING FIGURES")
    
    plot_3d_surface(model)
    
    plot_3d_solutions(best)

    plot_forward_results(y_test, preds)
    plot_inverse_landscape(model, target)
    plot_multiple_solutions(best)
    check_target_feasibility(model, target)
    plot_3d_landscape(model, target)

    print("\n✅ DONE — SYSTEM READY")


# ─────────────────────────────────────────────
# EXECUTION
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from db import experiments_to_ml_df

    df = experiments_to_ml_df()
    run_pipeline(df, target=0.3)