import streamlit as st
import pandas as pd
import numpy as np
import tempfile, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import (insert_experiment, get_all_experiments, delete_experiment,
                update_experiment, bulk_insert_from_df, POLYMER_OPTIONS, SOLVENT_OPTIONS)

# translations for UI english only 
def show():
    st.title("Data Entry")
    tab1, tab2, tab3 = st.tabs(["✏️ Manual Entry", "📤 Import CSV / Excel", "🗂️ Manage Data"])

    with tab1: _manual_form()
    with tab2: _import_tab()
    with tab3: _manage_tab()


# ─────────────────────────────────────────────────────────────────────────────
def _manual_form():
    st.markdown("### New Experiment")

    with st.form("new_exp_form", clear_on_submit=True):

        # ── Polymères
        st.markdown('<div class="section-title">🧪 Polymers</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        with c1:
            p1 = st.selectbox("Polymer 1 *", POLYMER_OPTIONS, key="f_p1")
        with c2:
            p1r = st.number_input("Ratio P1 (%w/w) *", 0.1, 100.0, 10.0, 0.5, key="f_p1r")
        with c3:
            p2 = st.selectbox("Polymer 2", ["NONE"]+POLYMER_OPTIONS, key="f_p2")
        with c4:
            p2r = st.number_input("Ratio P2 (%w/w)", 0.0, 100.0, 0.0, 0.5, key="f_p2r")

        # ── Solvants
        st.markdown('<div class="section-title">🧫 Solvents</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        with c1:
            s1 = st.selectbox("Solvent 1 *", SOLVENT_OPTIONS, key="f_s1")
        with c2:
            s1r = st.number_input("Fraction solvent 1 *", 0.0, 1.0, 1.0, 0.05, key="f_s1r")
        with c3:
            s2 = st.selectbox("Solvent 2", ["NONE"]+SOLVENT_OPTIONS, key="f_s2")
        with c4:
            s2r = st.number_input("Fraction solvent 2", 0.0, 1.0, 0.0, 0.05, key="f_s2r")

        # ── Procédé
        st.markdown('<div class="section-title">⚡ Process Parameters</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        with c1: voltage  = st.number_input("Voltage (kV) *",   0.1, 50.0, 15.0, 0.5)
        with c2: flow     = st.number_input("Flow (mL/h) *",   0.01, 10.0, 0.5, 0.05)
        with c3: distance = st.number_input("Distance (cm) *",  1.0, 50.0, 15.0, 0.5)
        with c4: operator = st.text_input("Operator", placeholder="Name / initialses")

        # ── Résultat
        st.markdown('<div class="section-title">📏 Results</div>', unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        with c1:
            diameter = st.number_input("Diameter measured (µm) *", 0.001, 500.0, 0.5,
                                       format="%.4f", step=0.001)
        with c2:
            bead = st.selectbox("Beads (bead)", [0, 1],
                                format_func=lambda x: "No (0)" if x==0 else "Yes (1)")
        with c3:
            st.write("")

        # ── Optionnel
        with st.expander("🔬 Solution Properties and Environmental Conditions (optionnel)"):
            c1,c2,c3 = st.columns(3)
            with c1:
                sol_visc = st.number_input("Viscosity solution (cP)",   0.0, value=0.0)
                sol_cond = st.number_input("Conductivity solution",      0.0, value=0.0)
                sol_st   = st.number_input("Surface tension solution (mN/m)",0.0, value=0.0)
            with c2:
                vs1 = st.number_input("Viscosity solvent 1 (cP)",   0.0, value=0.0)
                vs2 = st.number_input("Viscosity solvent 2 (cP)",   0.0, value=0.0)
                dc1 = st.number_input("Dielectric constant solvent 1",  0.0, value=0.0)
                dc2 = st.number_input("Dielectric constant solvent 2",  0.0, value=0.0)
            with c3:
                st1 = st.number_input("Surface tension solvent 1 (mN/m)", 0.0, value=0.0)
                st2 = st.number_input("Surface tension solvent 2 (mN/m)", 0.0, value=0.0)
                temp  = st.number_input("Temperature (°C)", 0.0, 100.0, 25.0)
                humid = st.number_input("Humidity (%)",     0.0, 100.0, 40.0)

        notes = st.text_area("Notes / observations")
        submitted = st.form_submit_button("Save", type="primary")

    if submitted:
        errs = []
        if not p1 or p1 == "Autre": errs.append("Polymer 1 requis")
        if p1r <= 0:   errs.append("Ratio polymer 1 > 0")
        if voltage <= 0: errs.append("Voltage > 0")
        if flow <= 0:    errs.append("Flow > 0")
        if distance <= 0:errs.append("Distance > 0")
        if diameter <= 0:errs.append("Diameter > 0")

        if errs:
            for e in errs: st.error(f"❌ {e}")
            return

        def _nan(v): return float(v) if v and float(v) > 0 else None

        data = {
            "polymer_1":         p1.upper().strip(),
            "polymer_2":         (p2 or "NONE").upper().strip(),
            "polymer_1_ratio_ww": p1r,
            "polymer_2_ratio_ww": p2r,
            "solvent_1":         s1.upper().strip(),
            "solvent_2":         (s2 or "NONE").upper().strip(),
            "solvent_ratio_1":   s1r,
            "solvent_ratio_2":   s2r,
            "voltage_kv":        voltage,
            "distance_cm":       distance,
            "flow_rate_ml_hr":   flow,
            "temperature":       temp,
            "humidity":          humid,
            "solution_viscosity":      _nan(sol_visc),
            "solution_conductivity":   _nan(sol_cond),
            "solution_surface_tension":_nan(sol_st),
            "surface_tension_s1": _nan(st1),
            "surface_tension_s2": _nan(st2),
            "dielectric_s1":      _nan(dc1),
            "dielectric_s2":      _nan(dc2),
            "viscosity_s1":       _nan(vs1),
            "viscosity_s2":       _nan(vs2),
            "diameter_um":        diameter,
            "bead":               bead,
            "operator":           operator,
            "notes":              notes,
        }
        sid = insert_experiment(data)
        st.success(f"✅ Expérience **{sid}** enregistrée !")
        st.balloons()


# ─────────────────────────────────────────────────────────────────────────────
def _import_tab():
    st.markdown("### Import CSV / Excel")
    st.markdown("""
    Colonnes minimales requises dans le fichier :
    `polymer_1`, `polymer_1_ratioww` (ou `polymer_1_ratio_ww`),
    `a_type_of_solvent1`, `applied_voltagekv`, `syringe_pump_speedmlhr`,
    `collectoer_distancecm`, `diameter_um`
    """)

    f = st.file_uploader("Choose a file", type=["csv","xlsx","xls"])
    if not f:
        # Template download
        st.markdown("---")
        _template_download()
        return

    try:
        if f.name.endswith(".csv"):
            preview = pd.read_csv(f)
        else:
            preview = pd.read_excel(f)
        st.success(f"File read : {len(preview)} rows, {len(preview.columns)} columns")
        st.dataframe(preview.head(6), width="stretch")
        f.seek(0)
    except Exception as e:
        st.error(f"Error reading file : {e}")
        return

    col1, col2 = st.columns([1,3])
    with col1:
        if st.button("Import", type="primary"):
            with st.spinner("Processing…"):
                try:
                    from ml.processor import ElectrospinningDatasetProcessor
                    proc = ElectrospinningDatasetProcessor()
                    with tempfile.NamedTemporaryFile(delete=False, suffix="."+f.name.split(".")[-1]) as tmp:
                        tmp.write(f.read())
                        tmp_path = tmp.name
                    df_proc, report = proc.process_file(
                        tmp_path, generate_ids=True, fill_defaults=True, clean=True
                    )
                    os.unlink(tmp_path)
                    n = bulk_insert_from_df(df_proc)
                    st.success(f" {n} experiences imported !")
                    if report and report.get("recommendations"):
                        with st.expander("⚠️ Warnings"):
                            for r in report["recommendations"]:
                                st.warning(r)
                except Exception as e:
                    st.error(f"Error importing : {e}")
                    import traceback; st.code(traceback.format_exc())

    st.markdown("---")
    _template_download()


def _template_download():
    st.markdown("#### 📥 Download CSV Template")
    tmpl = pd.DataFrame({
        "polymer_1":["PCL","PLA","PCL"],
        "polymer_2":["NONE","NONE","GL"],
        "polymer_1_ratioww":[10.0,8.0,8.0],
        "polymer_2_ratioww":[0.0,0.0,2.0],
        "a_type_of_solvent1":["CHF","DMF","HFIP"],
        "a_type_of_solvent2":["NONE","NONE","NONE"],
        "solvent_ratio_1":[1.0,1.0,1.0],
        "solvent_ratio_2":[0.0,0.0,0.0],
        "applied_voltagekv":[15.0,18.0,12.0],
        "syringe_pump_speedmlhr":[0.5,0.8,0.3],
        "collectoer_distancecm":[15.0,12.0,18.0],
        "diameter_um":[0.35,0.52,0.28],
        "bead":[0,0,0],
    })
    st.download_button("📥 Template CSV", tmpl.to_csv(index=False).encode(),
                       "template_electrospinning.csv","text/csv")


# ─────────────────────────────────────────────────────────────────────────────
def _manage_tab():
    st.markdown("### Manage Experiments")
    df = get_all_experiments()
    if df.empty:
        st.info("No experiments registered.")
        return

    search = st.text_input("🔍 Search (ID, polymer, solvent…)")
    if search:
        mask = df.astype(str).apply(lambda c: c.str.contains(search, case=False)).any(axis=1)
        df_show = df[mask]
    else:
        df_show = df

    disp_cols = [c for c in ["id","sample_id","polymer_1","solvent_1",
                               "voltage_kv","diameter_um","bead","created_at"]
                 if c in df_show.columns]
    st.dataframe(df_show[disp_cols], width="stretch", hide_index=True)
    st.caption(f"{len(df_show)} expériences affichées")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🗑️ Delete")
        ids = df["id"].tolist()
        sids = df["sample_id"].tolist()
        labels = [f"{sid} (id={eid})" for sid,eid in zip(sids,ids)]
        sel = st.selectbox("Select", ids, format_func=lambda x: labels[ids.index(x)])
        if st.button("Delete", type="secondary"):
            delete_experiment(sel)
            st.success("Deleted.")
            st.rerun()
    with c2:
        st.markdown("#### 📥 Export")
        csv = df.to_csv(index=False).encode()
        st.download_button("📥 Export CSV", csv,
                           "experiments_export.csv", "text/csv")