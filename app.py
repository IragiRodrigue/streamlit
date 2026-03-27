import streamlit as st
import sys, os

st.set_page_config(
    page_title="ElectroSpin Lab",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

/* ===== Layout spacing ===== */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

/* ===== Sidebar ===== */
[data-testid="stSidebar"] {
    border-right: 1px solid var(--secondary-background-color);
}

/* ===== Cards ===== */
.card {
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.15);
    transition: all 0.2s ease;
}
.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}

/* ===== Metric ===== */
.metric-title {
    font-size: 0.75rem;
    opacity: 0.7;
    text-transform: uppercase;
    letter-spacing: .05em;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 600;
}

/* ===== Status colors ===== */
.good  { border-left: 4px solid #22c55e; }
.warn  { border-left: 4px solid #f59e0b; }
.bad   { border-left: 4px solid #ef4444; }

/* ===== Section title ===== */
.section-title {
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.6rem;
    opacity: 0.7;
}

/* ===== Buttons ===== */
.stButton > button {
    border-radius: 8px;
    padding: 0.4rem 1rem;
}

/* ===== Tabs ===== */
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 0.5rem 1rem;
}

</style>
""", unsafe_allow_html=True)



# ── Ensure project root on path ───────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Init DB ───────────────────────────────────────────────────────────────────
from db import init_db
init_db()

# ── Navigation ────────────────────────────────────────────────────────────────
PAGES = {
    "Home":          "pages_old.data_entry",
    # "Data Entry":   "pages_old.data_entry",
    "Dataset":          "pages_old.dataset_view",
    "Training":     "pages_old.training",
    # "Modèle Inverse":     "pages_old.inverse_training",
    "Predictions":      "pages_old.predictions",
    # "Inverse Design":   "pages_old.inverse_design",
    # "Analysis":          "pages_old.analysis",
}

ICONS = {
    "Home": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M3 10L12 3l9 7v10a1 1 0 0 1-1 1h-6v-6H10v6H4a1 1 0 0 1-1-1V10z"/>
    </svg>""",

    "Data Entry": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M4 4h16v16H4z M8 8h8v2H8z M8 12h5v2H8z"/>
    </svg>""",

    "Dataset": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M3 5h18v4H3z M3 10h18v4H3z M3 15h18v4H3z"/>
    </svg>""",

    "Training": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M12 2l4 4-4 4-4-4 4-4zm0 12a6 6 0 100 12 6 6 0 000-12z"/>
    </svg>""",

    "Predictions": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M3 12h18M12 3v18"/>
    </svg>""",

    "Inverse Design": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M12 4v16M4 12h16"/>
    </svg>""",

    "Analysis": """<svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
        <path d="M4 20h16M6 16l4-4 4 4 4-8"/>
    </svg>""",
}

with st.sidebar:
    st.markdown("### 🧵 BBM Lab")
    st.caption("Electrospinning AI Platform")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        label_visibility="collapsed"
    )

    st.markdown("---")

    from db import get_experiment_count, get_active_model_record
    n = get_experiment_count()
    rec = get_active_model_record()

    st.markdown("#### 📊 Status")

    st.markdown(f"""
    <div class="card">
        <div class="metric-title">Experiments</div>
        <div class="metric-value">{n}</div>
    </div>
    """, unsafe_allow_html=True)

    if rec:
        algo = rec.get("algorithm", "unknown")
        r2 = rec.get("r2_test")

        status_class = "good" if r2 and r2 > 0 else "bad"

        st.markdown(f"""
        <div class="card {status_class}">
            <div class="metric-title">Active Model</div>
            <div class="metric-value">{algo.upper()}</div>
            <div style="font-size:0.8rem; opacity:0.7;">
                R² = {round(r2, 3) if r2 is not None else "N/A"}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("No active model")

    st.markdown("---")
    st.caption("v2.0 — BBM Lab")

import importlib
mod = importlib.import_module(PAGES[page])
mod.show()