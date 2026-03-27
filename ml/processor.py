"""
ml/processor.py — ElectrospinningDatasetProcessor (bugs corrigés)
Bug #7 : IsoForest retiré de clean_and_impute (appliqué une seule fois dans features.py)
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import re
import warnings

warnings.filterwarnings("ignore")


class ElectrospinningDatasetProcessor:

    REQUIRED_COLUMNS = [
        "applied_voltagekv", "syringe_pump_speedmlhr",
        "polymer_1_ratioww", "polymer_2_ratioww",
        "collectoer_distancecm", "diameter_um",
        "polymer_1", "polymer_2",
        "a_type_of_solvent1", "a_type_of_solvent2",
        "solvent_ratio_1", "solvent_ratio_2",
    ]

    COLUMN_MAPPINGS = {
        "diameter(μm)":            "diameter_um",
        "diameter(um)":            "diameter_um",
        "collectoer distance(cm)": "collectoer_distancecm",
        "collector distance(cm)":  "collectoer_distancecm",
        "applied voltage(kv)":     "applied_voltagekv",
        "voltage(kv)":             "applied_voltagekv",
        "syringe pump speed(ml/hr)":"syringe_pump_speedmlhr",
        "flow rate(ml/hr)":        "syringe_pump_speedmlhr",
        "a type of solvent1":      "a_type_of_solvent1",
        "a type of solvent2":      "a_type_of_solvent2",
        "solvent ratio 1":         "solvent_ratio_1",
        "solvent ratio 2":         "solvent_ratio_2",
        "polymer 1 ratio(w/w%)":   "polymer_1_ratioww",
        "polymer 2 ratio(w/w%)":   "polymer_2_ratioww",
        "polymer 1":               "polymer_1",
        "polymer 2":               "polymer_2",
        "surface tension solvent1(mn/m)": "surface_tension_solvent1mnm",
        "surface tension solvent2":       "surface_tension_solvent2",
        "dielectric constant solvent1":   "dielectric_constant_solvent1",
        "dielectric constant solvent2":   "dielectric_constant_solvent2",
        "viscosity solvent1(cp)":  "viscosity_solvent1cp",
        "viscosity solvent2":      "viscosity_solvent2",
        "solution surface tension":"solution_surface_tension",
        "solution conductivity":   "solution_conductivity",
        "solution viscosity":      "solution_viscosity",
    }

    SOLVENT_PROPS = {
        "DMC":  (28.12, 3.1,  0.59), "FA":   (37.0,  58.0, 1.8),
        "LA":   (45.0,  40.0, 35.0), "AA":   (27.8,  6.6,  1.22),
        "TFE":  (21.1,  26.7, 1.78), "GAA":  (27.6,  6.2,  1.22),
        "CHF":  (27.1,  4.8,  0.54), "MT":   (22.6,  32.6, 0.59),
        "AE":   (23.7,  20.7, 0.32), "HFIP": (16.1,  16.7, 1.6),
        "DMF":  (37.1,  36.7, 0.92), "DMK":  (23.0,  20.7, 0.32),
        "DCM":  (28.1,  8.93, 0.44), "THF":  (26.4,  7.58, 0.46),
        "DMSO": (43.7,  47.0, 1.99), "NONE": (0.0,   0.0,  0.0),
    }
       
    def normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        norm = {}
        for col in df.columns:
            n = str(col).lower().strip()
            n = re.sub(r"[^\w\s]", "", n)
            n = re.sub(r"\s+", "_", n)
            norm[col] = n
        df = df.rename(columns=norm)
        final = {}
        for col in df.columns:
            if col in self.COLUMN_MAPPINGS:
                final[col] = self.COLUMN_MAPPINGS[col]
            else:
                final[col] = col
        df = df.rename(columns=final)
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        return df

    def generate_sample_ids(self, df: pd.DataFrame, prefix="EXP") -> pd.DataFrame:
        import re as _re
        start = 1
        if "sample_id" in df.columns:
            nums = df["sample_id"].astype(str).str.extract(r"(\d+)")[0].dropna().astype(int)
            if not nums.empty:
                start = nums.max() + 1
        ids = [f"{prefix}_{start+i:03d}_A" for i in range(len(df))]
        if "sample_id" not in df.columns:
            df.insert(0, "sample_id", ids)
        else:
            mask = df["sample_id"].isnull() | (df["sample_id"].astype(str) == "")
            df.loc[mask, "sample_id"] = [ids[j] for j in range(int(mask.sum()))]
        return df

    def fill_solvent_properties(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ["polymer_1","polymer_2","a_type_of_solvent1","a_type_of_solvent2"]:
            if col in df.columns:
                df[col] = (df[col].astype(str).str.strip()
                           .str.replace("\u200b","",regex=False).str.upper())
        df = df.replace(["","  ","NA","-","None","nan"], np.nan)
        for col in ["polymer_1","polymer_2"]:
            if col in df.columns:
                df[col] = df[col].replace("GELATIN","GL")

        numeric_cols = [
            "solvent_ratio_1","solvent_ratio_2","polymer_1_ratioww","polymer_2_ratioww",
            "surface_tension_solvent1mnm","surface_tension_solvent2",
            "viscosity_solvent1cp","viscosity_solvent2",
            "dielectric_constant_solvent1","dielectric_constant_solvent2",
            "collectoer_distancecm","applied_voltagekv","syringe_pump_speedmlhr","diameter_um",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for s_col, st_col, dc_col, v_col in [
            ("a_type_of_solvent1","surface_tension_solvent1mnm","dielectric_constant_solvent1","viscosity_solvent1cp"),
            ("a_type_of_solvent2","surface_tension_solvent2","dielectric_constant_solvent2","viscosity_solvent2"),
        ]:
            if s_col not in df.columns:
                continue
            for solv,(st,dc,visc) in self.SOLVENT_PROPS.items():
                mask = df[s_col] == solv
                if st_col in df.columns:
                    df.loc[mask, st_col] = df.loc[mask, st_col].fillna(st)
                if dc_col in df.columns:
                    df.loc[mask, dc_col] = df.loc[mask, dc_col].fillna(dc)
                if v_col in df.columns:
                    df.loc[mask, v_col] = df.loc[mask, v_col].fillna(visc)

        df["polymer_total_ratio"] = (
            df.get("polymer_1_ratioww", pd.Series(0, index=df.index)).fillna(0)
            + df.get("polymer_2_ratioww", pd.Series(0, index=df.index)).fillna(0)
        )
        for prop, s1_col, s2_col, out_col in [
            ("st","surface_tension_solvent1mnm","surface_tension_solvent2","solution_surface_tension"),
            ("dc","dielectric_constant_solvent1","dielectric_constant_solvent2","solution_conductivity"),
            ("v", "viscosity_solvent1cp","viscosity_solvent2","solution_viscosity"),
        ]:
            if out_col in df.columns and s1_col in df.columns and s2_col in df.columns:
                mix = (df["solvent_ratio_1"].fillna(1)*df[s1_col].fillna(0)
                       + df["solvent_ratio_2"].fillna(0)*df[s2_col].fillna(0))
                df[out_col] = df[out_col].fillna(mix * df["polymer_total_ratio"])

        if "temperature" in df.columns:
            df["temperature"] = df["temperature"].fillna(
                df["temperature"].mean() if df["temperature"].notna().any() else 25.0
            )

        df = df.drop_duplicates()
        return df

    def clean_and_impute(self, df: pd.DataFrame, strategy="median") -> pd.DataFrame:
        """Bug #7 : IsoForest RETIRÉ — géré dans features.py uniquement."""
        df = df.copy()
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            imp = SimpleImputer(strategy=strategy)
            df.loc[:, num_cols] = imp.fit_transform(df[num_cols])
        for col in df.select_dtypes(exclude=[np.number]).columns:
            if col != "sample_id" and df[col].isnull().any():
                mode = df[col].mode()
                df[col] = df[col].fillna(mode[0] if len(mode) > 0 else "NONE")
        return df

    def validate(self, df: pd.DataFrame) -> dict:
        report = {
            "total_samples": len(df),
            "missing_values": {},
            "outliers": {},
            "duplicates": int(df.drop(columns=["sample_id"],errors="ignore").duplicated().sum()),
            "recommendations": [],
        }
        for col in df.columns:
            if col == "sample_id": continue
            miss = int(df[col].isnull().sum())
            report["missing_values"][col] = miss
            if miss > 0:
                report["recommendations"].append(f"'{col}' : {miss} valeurs manquantes")
        if report["duplicates"] > 0:
            report["recommendations"].append(f"{report['duplicates']} lignes dupliquées")
        for col in df.select_dtypes(include=[np.number]).columns:
            vals = df[col].dropna()
            if len(vals) > 3:
                Q1,Q3 = vals.quantile(0.25), vals.quantile(0.75)
                n_out = int(((vals < Q1-1.5*(Q3-Q1))|(vals > Q3+1.5*(Q3-Q1))).sum())
                report["outliers"][col] = n_out
        return report

    def process_file(self, file_path: str, generate_ids=True, fill_defaults=True,
                     clean=True, validate=True):
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif file_path.endswith((".xlsx",".xls")):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Format non supporté (.csv, .xlsx, .xls)")

        df = self.normalize_column_names(df)
        if fill_defaults:
            df = self.fill_solvent_properties(df)
            print(f"Après normalisation : {len(df)} lignes, {len(df.columns)} colonnes")
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        if generate_ids:
            df = self.generate_sample_ids(df)
        if clean:
            df = self.clean_and_impute(df)

        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes requises manquantes après normalisation : {missing}")

        report = self.validate(df) if validate else None
        return df, report