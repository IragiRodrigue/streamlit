"""
ml/inverse_design.py — Inverse Design Engine

Étant donné un diamètre cible (µm), trouver les paramètres d'électrospinning
optimaux par plusieurs stratégies :
  1. Bayesian Optimization (scipy.optimize.differential_evolution) — robuste, global
  2. Grid Search sur l'espace des paramètres discrets — exhaustif, lent
  3. Nearest Neighbor sur le dataset existant — rapide, interpolatif

Contraintes physiques respectées à chaque évaluation.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import warnings

warnings.filterwarnings("ignore")

EPS = 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# Contraintes physiques
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DesignConstraints:
    """Bornes physiques pour chaque paramètre procédé."""
    voltage_min:    float = 5.0
    voltage_max:    float = 30.0
    flow_min:       float = 0.05
    flow_max:       float = 5.0
    distance_min:   float = 5.0
    distance_max:   float = 30.0
    ratio_min:      float = 3.0
    ratio_max:      float = 30.0

    def bounds(self) -> list[tuple]:
        """Retourne [(min,max), ...] dans l'ordre : voltage, flow, distance, ratio."""
        return [
            (self.voltage_min,  self.voltage_max),
            (self.flow_min,     self.flow_max),
            (self.distance_min, self.distance_max),
            (self.ratio_min,    self.ratio_max),
        ]


@dataclass
class InverseResult:
    """Un résultat du design inverse."""
    voltage_kv:         float
    flow_ml_hr:         float
    distance_cm:        float
    polymer_ratio_ww:   float
    predicted_diameter: float
    target_diameter:    float
    error_um:           float
    error_pct:          float
    polymer_1:          str
    solvent_1:          str
    method:             str
    score:              float = 0.0     # plus bas = meilleur (|erreur|)
    rank:               int   = 1

    def to_dict(self) -> dict:
        return {
            "Rang":              self.rank,
            "Polymère":          self.polymer_1,
            "Solvant":           self.solvent_1,
            "Tension (kV)":      round(self.voltage_kv,   2),
            "Débit (mL/h)":      round(self.flow_ml_hr,   3),
            "Distance (cm)":     round(self.distance_cm,  1),
            "Ratio polymère (%)":round(self.polymer_ratio_ww, 1),
            "Ø prédit (µm)":     round(self.predicted_diameter, 4),
            "Ø cible (µm)":      round(self.target_diameter,    4),
            "Erreur (µm)":       round(self.error_um,  4),
            "Erreur (%)":        round(self.error_pct, 2),
            "Méthode":           self.method,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Moteur principal
# ─────────────────────────────────────────────────────────────────────────────
class InverseDesignEngine:

    def __init__(self, pipeline, features: list, constraints: DesignConstraints = None):
        self.pipeline    = pipeline
        self.features    = features
        self.constraints = constraints or DesignConstraints()

    # ── Prédiction interne ────────────────────────────────────────────────────
    def _predict(self, voltage, flow, distance, ratio, polymer, solvent_1,
                 solvent_2="NONE", ratio_2=0.0) -> float:
        from ml.features import build_prediction_input
        params = {
            "polymer_1":          polymer,
            "polymer_2":          "NONE",
            "polymer_1_ratio_ww": ratio,
            "polymer_2_ratio_ww": ratio_2,
            "solvent_1":          solvent_1,
            "solvent_2":          solvent_2,
            "solvent_ratio_1":    1.0 if solvent_2 == "NONE" else 0.7,
            "solvent_ratio_2":    0.0 if solvent_2 == "NONE" else 0.3,
            "voltage_kv":         voltage,
            "distance_cm":        distance,
            "flow_rate_ml_hr":    flow,
            "solution_viscosity": None,
            "solution_conductivity": None,
            "solution_surface_tension": None,
        }
        X = build_prediction_input(params)
        missing = [f for f in self.features if f not in X.columns]
        for c in missing:
            X[c] = 0.0
        log_pred = self.pipeline.predict(X[self.features])
        return float(np.exp(log_pred[0]))

    # ── Méthode 1 : Optimisation différentielle (globale) ─────────────────────
    def optimize_differential_evolution(
        self,
        target_um: float,
        polymer: str,
        solvent: str,
        n_top: int = 5,
        maxiter: int = 300,
        popsize: int = 20,
        progress_cb=None,
    ) -> list[InverseResult]:
        from scipy.optimize import differential_evolution

        bounds = self.constraints.bounds()
        log_target = np.log(target_um + EPS)
        results = []

        def objective(x):
            v, f, d, r = x
            try:
                pred = self._predict(v, f, d, r, polymer, solvent)
                return (np.log(pred + EPS) - log_target) ** 2
            except Exception:
                return 1e6

        if progress_cb:
            progress_cb(f"Optimisation différentielle : {polymer} / {solvent}…")

        # Lance plusieurs seeds pour diversité
        seeds = [42, 123, 7, 99, 13][:max(1, n_top)]
        for seed in seeds:
            try:
                res = differential_evolution(
                    objective, bounds,
                    maxiter=maxiter, popsize=popsize,
                    tol=1e-8, seed=seed, polish=True,
                    mutation=(0.5, 1.5), recombination=0.9,
                    workers=1,
                )
                v, f, d, r = res.x
                pred = self._predict(v, f, d, r, polymer, solvent)
                err  = abs(pred - target_um)
                results.append(InverseResult(
                    voltage_kv=v, flow_ml_hr=f, distance_cm=d, polymer_ratio_ww=r,
                    predicted_diameter=pred, target_diameter=target_um,
                    error_um=err, error_pct=err/target_um*100,
                    polymer_1=polymer, solvent_1=solvent,
                    method="Differential Evolution",
                    score=err,
                ))
            except Exception as e:
                if progress_cb: progress_cb(f"  ⚠ seed={seed} : {e}")

        results.sort(key=lambda r: r.score)
        for i, r in enumerate(results[:n_top]):
            r.rank = i + 1
        return results[:n_top]

    # ── Méthode 2 : Grid Search dense ─────────────────────────────────────────
    def optimize_grid_search(
        self,
        target_um: float,
        polymer: str,
        solvent: str,
        n_grid: int = 8,
        n_top: int = 5,
        progress_cb=None,
    ) -> list[InverseResult]:
        c = self.constraints
        voltages   = np.linspace(c.voltage_min,  c.voltage_max,  n_grid)
        flows      = np.linspace(c.flow_min,      c.flow_max,     n_grid)
        distances  = np.linspace(c.distance_min,  c.distance_max, n_grid)
        ratios     = np.linspace(c.ratio_min,      c.ratio_max,    n_grid)

        total = n_grid ** 4
        if progress_cb:
            progress_cb(f"Grid search : {total:,} combinaisons…")

        # Vectorisation partielle par ratio/distance pour réduire les appels
        candidates = []
        log_target = np.log(target_um + EPS)

        for r in ratios:
            for v in voltages:
                for d in distances:
                    for f in flows:
                        try:
                            pred = self._predict(v, f, d, r, polymer, solvent)
                            err  = abs(pred - target_um)
                            candidates.append((err, v, f, d, r, pred))
                        except Exception:
                            pass

        candidates.sort(key=lambda x: x[0])
        results = []
        for i, (err, v, f, d, r, pred) in enumerate(candidates[:n_top]):
            results.append(InverseResult(
                voltage_kv=v, flow_ml_hr=f, distance_cm=d, polymer_ratio_ww=r,
                predicted_diameter=pred, target_diameter=target_um,
                error_um=err, error_pct=err/target_um*100,
                polymer_1=polymer, solvent_1=solvent,
                method="Grid Search",
                score=err, rank=i+1,
            ))
        return results

    # ── Méthode 3 : Nearest Neighbor sur dataset ──────────────────────────────
    def optimize_nearest_neighbor(
        self,
        target_um: float,
        df_experiments: pd.DataFrame,
        polymer: Optional[str] = None,
        solvent: Optional[str] = None,
        n_top: int = 5,
        progress_cb=None,
    ) -> list[InverseResult]:
        """
        Cherche dans le dataset existant les conditions qui,
        passées dans le modèle, donnent un diamètre le plus proche de la cible.
        """
        if df_experiments.empty:
            return []

        if progress_cb:
            progress_cb("Nearest Neighbor sur le dataset…")

        df = df_experiments.copy()

        # Renommage DB → ML si nécessaire
        col_map = {
            "voltage_kv":       "voltage_kv",
            "flow_rate_ml_hr":  "flow_rate_ml_hr",
            "distance_cm":      "distance_cm",
            "polymer_1_ratio_ww":"polymer_1_ratio_ww",
        }
        # Filtre polymère/solvant
        p_col = "polymer_1" if "polymer_1" in df.columns else None
        s_col = "solvent_1"  if "solvent_1" in df.columns else None

        if polymer and p_col:
            df = df[df[p_col].str.upper() == polymer.upper()]
        if solvent and s_col:
            df = df[df[s_col].str.upper() == solvent.upper()]

        if df.empty:
            if progress_cb: progress_cb("  Aucune ligne après filtrage polymère/solvant.")
            return []

        results = []
        for _, row in df.iterrows():
            try:
                v = float(row.get("voltage_kv", row.get("applied_voltagekv", 15)))
                f = float(row.get("flow_rate_ml_hr", row.get("syringe_pump_speedmlhr", 0.5)))
                d = float(row.get("distance_cm", row.get("collectoer_distancecm", 15)))
                r = float(row.get("polymer_1_ratio_ww", row.get("polymer_1_ratioww", 10)))
                p = str(row.get("polymer_1","PCL")).upper()
                s = str(row.get("solvent_1", row.get("a_type_of_solvent1","DMF"))).upper()

                pred = self._predict(v, f, d, r, p, s)
                err  = abs(pred - target_um)
                results.append(InverseResult(
                    voltage_kv=v, flow_ml_hr=f, distance_cm=d, polymer_ratio_ww=r,
                    predicted_diameter=pred, target_diameter=target_um,
                    error_um=err, error_pct=err/target_um*100,
                    polymer_1=p, solvent_1=s,
                    method="Nearest Neighbor",
                    score=err,
                ))
            except Exception:
                pass

        results.sort(key=lambda r: r.score)
        for i, r in enumerate(results[:n_top]):
            r.rank = i + 1
        return results[:n_top]

    # ── Méthode 4 : Pareto multi-objectif ─────────────────────────────────────
    def optimize_pareto(
        self,
        target_um: float,
        polymer: str,
        solvent: str,
        minimize_voltage: bool = True,
        minimize_flow: bool    = False,
        n_top: int = 5,
        n_grid: int = 10,
        progress_cb=None,
    ) -> list[InverseResult]:
        """
        Optimisation bi-objectif :
          - obj1 : |diamètre_prédit − cible|
          - obj2 : tension (si minimize_voltage) ou débit (si minimize_flow)
        Retourne le front de Pareto.
        """
        if progress_cb:
            progress_cb("Optimisation Pareto multi-objectif…")

        c = self.constraints
        voltages  = np.linspace(c.voltage_min,  c.voltage_max,  n_grid)
        flows     = np.linspace(c.flow_min,      c.flow_max,     n_grid)
        distances = np.linspace(c.distance_min,  c.distance_max, n_grid)
        ratios    = np.linspace(c.ratio_min,      c.ratio_max,    n_grid)

        candidates = []
        for r in ratios:
            for v in voltages:
                for d in distances:
                    for f in flows:
                        try:
                            pred = self._predict(v, f, d, r, polymer, solvent)
                            err  = abs(pred - target_um)
                            obj2 = v if minimize_voltage else (f if minimize_flow else d)
                            candidates.append((err, obj2, v, f, d, r, pred))
                        except Exception:
                            pass

        if not candidates:
            return []

        # Normaliser
        errs  = np.array([c[0] for c in candidates])
        obj2s = np.array([c[1] for c in candidates])
        errs_n  = (errs  - errs.min())  / (errs.max()  - errs.min()  + EPS)
        obj2s_n = (obj2s - obj2s.min()) / (obj2s.max() - obj2s.min() + EPS)

        # Front de Pareto simple (dominance)
        scores = errs_n + 0.3 * obj2s_n  # pondération
        order  = np.argsort(scores)

        results = []
        seen = set()
        for idx in order:
            err, o2, v, f, d, r, pred = candidates[idx]
            key = (round(v,1), round(f,2), round(d,1), round(r,1))
            if key in seen:
                continue
            seen.add(key)
            results.append(InverseResult(
                voltage_kv=v, flow_ml_hr=f, distance_cm=d, polymer_ratio_ww=r,
                predicted_diameter=pred, target_diameter=target_um,
                error_um=err, error_pct=err/target_um*100,
                polymer_1=polymer, solvent_1=solvent,
                method="Pareto multi-objectif",
                score=scores[idx],
            ))
            if len(results) >= n_top:
                break

        for i, r in enumerate(results):
            r.rank = i + 1
        return results

    # ── Combinaison multi-polymère / multi-solvant ────────────────────────────
    def run_full_search(
        self,
        target_um: float,
        polymers: list,
        solvents: list,
        method: str = "differential_evolution",
        n_top_per_combo: int = 2,
        n_top_total: int = 10,
        df_experiments: pd.DataFrame = None,
        progress_cb=None,
        **kwargs,
    ) -> list[InverseResult]:
        """
        Lance l'optimisation pour toutes les combinaisons polymère × solvant.
        """
        all_results = []
        total = len(polymers) * len(solvents)
        done  = 0

        for polymer in polymers:
            for solvent in solvents:
                done += 1
                if progress_cb:
                    progress_cb(f"[{done}/{total}] {polymer} / {solvent}…")

                try:
                    if method == "differential_evolution":
                        res = self.optimize_differential_evolution(
                            target_um, polymer, solvent,
                            n_top=n_top_per_combo, progress_cb=None, **kwargs)
                    elif method == "grid_search":
                        res = self.optimize_grid_search(
                            target_um, polymer, solvent,
                            n_top=n_top_per_combo, progress_cb=None, **kwargs)
                    elif method == "nearest_neighbor":
                        res = self.optimize_nearest_neighbor(
                            target_um, df_experiments or pd.DataFrame(),
                            polymer=polymer, solvent=solvent,
                            n_top=n_top_per_combo, progress_cb=None)
                    elif method == "pareto":
                        res = self.optimize_pareto(
                            target_um, polymer, solvent,
                            n_top=n_top_per_combo, progress_cb=None, **kwargs)
                    else:
                        res = []
                    all_results.extend(res)
                except Exception as e:
                    if progress_cb:
                        progress_cb(f"  ⚠ Erreur {polymer}/{solvent} : {e}")

        all_results.sort(key=lambda r: r.score)
        for i, r in enumerate(all_results[:n_top_total]):
            r.rank = i + 1
        return all_results[:n_top_total]