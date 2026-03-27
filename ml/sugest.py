import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

def suggest_experiments_advanced(model, X, df_raw, n_suggestions=15):
    """
    Suggest new experiments based on uncertainty + sparsity
    using your exact features
    """

    # --- Uncertainty (Random Forest / ensemble) ---
    try:
        all_preds = np.stack([tree.predict(X) for tree in model.estimators_], axis=1)
        uncertainty = np.std(all_preds, axis=1)
    except:
        uncertainty = np.zeros(len(X))

    # --- Density (data sparsity) ---
    nbrs = NearestNeighbors(n_neighbors=5).fit(X)
    distances, _ = nbrs.kneighbors(X)
    density = distances.mean(axis=1)

    # --- Score ---
    score = uncertainty + density

    df_score = df_raw.copy()
    df_score['score'] = score

    # --- Select worst zones ---
    worst = df_score.sort_values('score', ascending=False).head(n_suggestions)

    return worst


import numpy as np
import pandas as pd

def generate_massive_experiments(worst_df, n_total=100, save_path="massive_experiments.xlsx"):

    new_data = []

    # --- Global bounds (IMPORTANT 🔥 adapte selon ton labo) ---
    bounds = {
        "voltage": (5, 30),
        "distance": (8, 25),
        "flow": (0.5, 3.0),
        "poly_ratio": (0.5, 50),
        "sol_ratio": (0.0, 5.0)
    }

    n_exploit = int(n_total * 0.6)   # 60% autour des zones importantes
    n_explore = int(n_total * 0.4)   # 40% exploration globale

    # =========================
    # 🔴 1. EXPLOITATION
    # =========================
    for _, row in worst_df.iterrows():
        for _ in range(int(n_exploit / len(worst_df))):

            voltage  = np.clip(row['applied_voltagekv'] * np.random.uniform(0.8, 1.2), *bounds["voltage"])
            distance = np.clip(row['collectoer_distancecm'] * np.random.uniform(0.8, 1.2), *bounds["distance"])
            flow     = np.clip(row['syringe_pump_speedmlhr'] * np.random.uniform(0.8, 1.2), *bounds["flow"])

            # polymer ratios
            p1 = np.random.uniform(0.7, 1.0)
            p2 = 1 - p1

            # solvent ratios
            s1 = np.random.uniform(0.5, 1.0)
            s2 = 1 - s1

            new_data.append({
                "voltage_kV": round(voltage, 1),
                "distance_cm": round(distance, 1),
                "flow_ml_h": round(flow, 2),

                "poly1_ratio": round(p1, 2),
                "poly2_ratio": round(p2, 2),

                "sol_ratio_1": round(s1, 2),
                "sol_ratio_2": round(s2, 2),

                "polymer_1": row['polymer_1'],
                "polymer_2": row['polymer_2'],

                "solvent_1": row['a_type_of_solvent1'],
                "solvent_2": row['a_type_of_solvent2'],
            })

    # =========================
    # 🔵 2. EXPLORATION GLOBALE
    # =========================
    for _ in range(n_explore):

        voltage  = np.random.uniform(*bounds["voltage"])
        distance = np.random.uniform(*bounds["distance"])
        flow     = np.random.uniform(*bounds["flow"])

        p1 = np.random.uniform(0.5, 1.0)
        p2 = 1 - p1

        s1 = np.random.uniform(0.0, 1.0)
        s2 = 1 - s1

        # choisir polymère aléatoire
        row = worst_df.sample(1).iloc[0]

        new_data.append({
            "voltage_kV": round(voltage, 1),
            "distance_cm": round(distance, 1),
            "flow_ml_h": round(flow, 2),

            "poly1_ratio": round(p1, 2),
            "poly2_ratio": round(p2, 2),

            "sol_ratio_1": round(s1, 2),
            "sol_ratio_2": round(s2, 2),

            "polymer_1": row['polymer_1'],
            "polymer_2": row['polymer_2'],

            "solvent_1": row['a_type_of_solvent1'],
            "solvent_2": row['a_type_of_solvent2'],
        })

    df_new = pd.DataFrame(new_data).head(n_total)

    # --- Save ---
    df_new.to_excel(save_path, index=False)

    print(f"🔥 Generated {len(df_new)} experiments")
    print(f"📁 Saved to: {save_path}")

    return df_new


import numpy as np
import pandas as pd

def generate_new_experiments_advanced(worst_df, n_new=100, save_path="new_experiments.xlsx"):
    new_data = []

    for _, row in worst_df.iterrows():
        for _ in range(3):

            # --- Process parameters (avec bruit contrôlé) ---
            voltage  = row['applied_voltagekv'] * np.random.uniform(0.85, 1.15)
            distance = row['collectoer_distancecm'] * np.random.uniform(0.85, 1.15)
            flow     = row['syringe_pump_speedmlhr'] * np.random.uniform(0.85, 1.15)

            # --- Polymer ratios ---
            p1 = row['polymer_1_ratioww']
            p2 = row.get('polymer_2_ratioww', 0)

            poly1 = p1 * np.random.uniform(0.9, 1.1)
            poly2 = p2 * np.random.uniform(0.9, 1.1)

            # --- Normalize polymer ratios (IMPORTANT 🔥) ---
            total_poly = poly1 + poly2 + 1e-6
            poly1 /= total_poly
            poly2 /= total_poly

            # --- Solvent ratios ---
            s1 = row.get('solvent_ratio_1', 1)
            s2 = row.get('solvent_ratio_2', 0)

            sol1 = s1 * np.random.uniform(0.9, 1.1)
            sol2 = s2 * np.random.uniform(0.9, 1.1)

            # --- Normalize solvent ratios ---
            total_sol = sol1 + sol2 + 1e-6
            sol1 /= total_sol
            sol2 /= total_sol

            # --- Rounding (REALISTIC LAB VALUES 🔥) ---
            new_sample = {
                "voltage_kV": round(voltage, 1),        # ex: 12.5 kV
                "distance_cm": round(distance, 1),      # ex: 15.2 cm
                "flow_ml_h": round(flow, 2),            # ex: 0.85 ml/h

                "poly1_ratio": round(poly1, 2),
                "poly2_ratio": round(poly2, 2),

                "sol_ratio_1": round(sol1, 2),
                "sol_ratio_2": round(sol2, 2),

                "polymer_1": row['polymer_1'],
                "polymer_2": row['polymer_2'],

                "solvent_1": row['a_type_of_solvent1'],
                "solvent_2": row['a_type_of_solvent2'],
            }

            new_data.append(new_sample)

    df_new = pd.DataFrame(new_data).head(n_new)

    # --- Save to Excel ---
    df_new.to_excel(save_path, index=False)

    print(f"✅ File saved: {save_path}")

    return df_new