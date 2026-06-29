#!/usr/bin/env python3
"""
Hotel Guest Segmentation Engine — Marketing Intelligence Dashboard
=================================================================
Production-ready Streamlit application for interactive guest profiling,
segment analytics, and bulk CSV tagging.

Author  : Senior ML Engineer (Portfolio Project)
Model   : K-Means Clustering (K=4) + PCA Visualisation
Stack   : Streamlit · Plotly Express · scikit-learn · Anthropic API
"""

from __future__ import annotations

import io
import os
import pickle
import warnings
from typing import Any

import joblib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hotel Segmentation Engine",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "## Hotel Guest Segmentation Engine\n"
            "Portfolio project — K-Means clustering pipeline for hotel marketing "
            "intelligence. Built with Streamlit, Plotly, and scikit-learn."
        )
    },
)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CONTINUOUS_FEATURES: list[str] = [
    "Age",
    "Average_Lead_Time",
    "Total_Revenue",
    "Bookings_Checked_In",
    "Bookings_Canceled",
]

# Persona archetypes mirror the rank-based assignment logic in the notebook.
# Order matters: the first archetype whose rank_metric wins for an unclaimed
# cluster gets that cluster; subsequent archetypes compete among the remainder.
PERSONA_ARCHETYPES: list[dict] = [
    {
        "name": "High-Value Senior Loyalists",
        "rank_metric": "Total_Revenue",
        "ascending": False,
        "icon": "👑",
        "color": "#7C3AED",
        "description": (
            "Older, highest-spending guests who book on short notice and almost never "
            "cancel. Likely repeat visitors with deep brand trust and loyalty."
        ),
        "campaign": (
            "VIP loyalty perks, early check-in / late check-out, dedicated concierge "
            "outreach, and exclusive suite-upgrade offers."
        ),
        "email_persona": (
            "a high-value, senior loyalty member who appreciates VIP treatment, "
            "exclusivity, and a seamless premium experience"
        ),
    },
    {
        "name": "Family & Leisure Forward-Planners",
        "rank_metric": "Average_Lead_Time",
        "ascending": False,
        "icon": "🏖️",
        "color": "#0891B2",
        "description": (
            "Guests who book vacations far in advance, suggesting deliberate, "
            "budget-conscious family or leisure trip planning."
        ),
        "campaign": (
            "Early-bird package discounts, family-suite bundles, seasonal holiday "
            "campaigns sent 3–6 months ahead of peak travel dates."
        ),
        "email_persona": (
            "a family-oriented leisure traveler who plans far in advance and "
            "loves a great deal paired with memorable experiences"
        ),
    },
    {
        "name": "Young Budget-Conscious Explorers",
        "rank_metric": "Bookings_Canceled",
        "ascending": False,
        "icon": "🎒",
        "color": "#D97706",
        "description": (
            "Younger guests with low average spend and a high cancellation rate — "
            "price-sensitive and likely comparison-shopping across properties."
        ),
        "campaign": (
            "Flash-sale emails, non-refundable discounted rate nudges, "
            "social-media-driven limited-time offers to reduce cancellation risk."
        ),
        "email_persona": (
            "a budget-conscious young traveler who is price-sensitive and "
            "easily attracted by urgency-driven flash deals and social proof"
        ),
    },
    {
        "name": "International Business Professionals",
        "rank_metric": "Bookings_Checked_In",
        "ascending": False,
        "icon": "💼",
        "color": "#059669",
        "description": (
            "Mid-to-high spend guests who book on short notice with low cancellation "
            "rates — consistent with recurring, reliable business travel patterns."
        ),
        "campaign": (
            "Corporate rate agreements, express check-in/check-out, loyalty-points-"
            "per-stay promotions, and weekday-focused targeted offers."
        ),
        "email_persona": (
            "a frequent business traveler who values efficiency, reliability, "
            "seamless logistics, and professional corporate perks"
        ),
    },
]

# Nationalities present in the synthetic training data (top 10 + Other bucket).
# When the app loads Kaggle-trained artifacts, top_nats is read from the saved
# pickle, so this constant is only the fallback for the synthetic pipeline.
SYNTHETIC_NATIONALITIES: list[str] = [
    "Brazil",
    "France",
    "Germany",
    "Ireland",
    "Italy",
    "Netherlands",
    "Portugal",
    "Spain",
    "United Kingdom",
    "United States",
]

ARTIFACTS_PATH = "hotel_guest_segmentation_model.pkl"
TOP_N_NATIONALITIES = 15
OPTIMAL_K = 4

# Keys present only in the notebook's minimal joblib bundle (not the full sklearn artifacts dict)
_NOTEBOOK_BUNDLE_KEYS = {"cluster_centers", "scaler_mean", "scaler_scale", "nationality_categories"}


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — dark enterprise theme
# ─────────────────────────────────────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* ── Global ── */
        html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
            border-right: 1px solid #334155;
        }

        /* ── KPI Cards ── */
        .kpi-card {
            background: linear-gradient(135deg, #1E293B 0%, #162032 100%);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            text-align: center;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.35);
        }
        .kpi-label {
            font-size: 0.7rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.5rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F1F5F9;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.72rem;
            color: #22D3EE;
            margin-top: 0.4rem;
        }

        /* ── Stat table rows (persona cards) ── */
        .stat-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.45rem 0;
            border-bottom: 1px solid #1E293B;
            font-size: 0.85rem;
        }
        .stat-label { color: #94A3B8; }
        .stat-value { color: #F1F5F9; font-weight: 600; }

        /* ── Inference result card ── */
        .result-card {
            background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
            border-radius: 18px;
            padding: 2rem 1.5rem;
            text-align: center;
            border: 2px solid #334155;
        }
        .result-persona-label {
            font-size: 0.72rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.4rem;
        }
        .result-persona-name {
            font-size: 1.3rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }
        .cluster-badge {
            display: inline-block;
            padding: 0.3rem 1.1rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            color: white;
            margin-top: 0.9rem;
            letter-spacing: 0.05em;
        }

        /* ── Email mockup ── */
        .email-mockup {
            background: #1E293B;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.75rem 2rem;
            font-family: 'Georgia', 'Times New Roman', serif;
            line-height: 1.8;
            color: #CBD5E1;
        }
        .email-header-block {
            border-bottom: 1px solid #334155;
            padding-bottom: 1rem;
            margin-bottom: 1.2rem;
            font-family: 'Inter', sans-serif;
        }
        .email-meta-label {
            font-size: 0.68rem;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.12em;
        }
        .email-footer {
            border-top: 1px solid #334155;
            margin-top: 1.25rem;
            padding-top: 0.8rem;
            font-size: 0.7rem;
            color: #475569;
            font-family: 'Inter', sans-serif;
        }

        /* ── Section title ── */
        .section-header {
            font-size: 1.05rem;
            font-weight: 600;
            color: #E2E8F0;
            margin: 0.5rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR  (exact replica of the notebook's pipeline)
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_guest_data(
    n_guests: int = 2_000, random_state: int = 42
) -> pd.DataFrame:
    """Return a structurally realistic synthetic hotel-guest DataFrame."""
    rng = np.random.default_rng(random_state)
    all_nationalities = [
        "Portugal", "United Kingdom", "Spain", "France", "Germany",
        "Brazil", "United States", "Italy", "Netherlands", "Ireland",
    ]
    personas = [
        # High-value senior loyalists
        {"age": (60, 7), "lead": (15, 7),  "rev": (1800, 300), "chk": 8.0, "can": 0.3,
         "nat_bias": ["Portugal", "United Kingdom"]},
        # Young budget explorers
        {"age": (24, 5), "lead": (95, 22), "rev": (350, 100),  "chk": 1.6, "can": 1.8,
         "nat_bias": ["Brazil", "Spain", "Italy"]},
        # International business professionals
        {"age": (40, 6), "lead": (10, 6),  "rev": (1200, 250), "chk": 5.0, "can": 0.4,
         "nat_bias": ["Germany", "United States", "Netherlands"]},
        # Family / leisure forward-planners
        {"age": (44, 7), "lead": (150, 28),"rev": (700, 150),  "chk": 3.0, "can": 0.8,
         "nat_bias": ["France", "Ireland"]},
    ]

    chunks: list[pd.DataFrame] = []
    sizes = np.full(len(personas), n_guests // len(personas))
    sizes[: n_guests % len(personas)] += 1

    for p, n in zip(personas, sizes):
        age       = np.clip(rng.normal(p["age"][0], p["age"][1], n), 18, 85)
        lead_time = np.clip(rng.normal(p["lead"][0], p["lead"][1], n), 0, None)
        revenue   = np.clip(rng.normal(p["rev"][0], p["rev"][1], n), 50, None)
        checkin   = np.clip(rng.poisson(p["chk"], n), 1, None)
        canceled  = np.clip(rng.poisson(p["can"], n), 0, None)

        is_home    = rng.random(n) < 0.75
        home_pick  = rng.choice(p["nat_bias"], size=n)
        noise_pick = rng.choice(all_nationalities, size=n)
        nationality = np.where(is_home, home_pick, noise_pick)

        chunks.append(pd.DataFrame({
            "Age":                age.round(0).astype(int),
            "Nationality":        nationality,
            "Average_Lead_Time":  lead_time.round(0).astype(int),
            "Total_Revenue":      revenue.round(2),
            "Bookings_Checked_In": checkin.astype(int),
            "Bookings_Canceled":  canceled.astype(int),
        }))

    df = pd.concat(chunks, ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.insert(0, "Guest_ID", [f"GST-{i:06d}" for i in range(1, len(df) + 1)])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PERSONA ASSIGNMENT  (rank-based, mirrors notebook logic exactly)
# ─────────────────────────────────────────────────────────────────────────────
def assign_personas_from_profile(profile: pd.DataFrame) -> dict[int, dict]:
    """
    Sequentially assign each cluster to its best-fitting persona archetype.
    Returns {cluster_id: archetype_dict}.
    """
    remaining = list(profile.index)
    assignments: dict[int, dict] = {}

    for archetype in PERSONA_ARCHETYPES:
        if not remaining:
            break
        candidates = profile.loc[remaining, archetype["rank_metric"]]
        winner = (
            candidates.idxmax()
            if not archetype["ascending"]
            else candidates.idxmin()
        )
        assignments[winner] = archetype
        remaining.remove(winner)

    # Graceful fallback for K > number of defined archetypes
    for leftover in remaining:
        assignments[leftover] = {
            "name":         f"Emerging Segment (Cluster {leftover})",
            "icon":         "🔍",
            "color":        "#64748B",
            "description":  "An additional segment beyond the four core archetypes. "
                            "Review aggregate stats to define a custom persona.",
            "campaign":     "Manual review recommended before launching a campaign.",
            "email_persona": "a guest with a unique behavioural profile",
        }

    return assignments


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK BUNDLE ADAPTER
# Converts the notebook's minimal NumPy-only joblib bundle into the full
# artifacts dict the Streamlit views expect.  The notebook does NOT persist
# df_clean / pca_viz_df / cluster_profile, so we regenerate those by scoring
# fresh synthetic data with the saved cluster centroids.
# ─────────────────────────────────────────────────────────────────────────────

def _inflate_notebook_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """
    Expand a notebook-format minimal bundle into the full artifacts dict.

    **When the bundle was produced by the updated Phase 7 notebook** (v1.1.0+)
    it contains ``df_clean``, ``cluster_profile``, ``cluster_sizes``,
    ``pca_viz_df``, and ``pca_explained`` — the real scored training data.
    Those are used directly so the dashboard reflects the actual guest population.

    **Legacy bundles** (v1.0.0, no ``df_clean``) fall back to regenerating
    synthetic data at the same scale as the real training run, scored with the
    saved cluster centroids.
    """
    from sklearn.decomposition import PCA as SklearnPCA

    nat_cats           = list(bundle["nationality_categories"])
    model_feature_cols = bundle["model_feature_cols"]
    scaler_mean        = bundle["scaler_mean"]
    scaler_scale       = bundle["scaler_scale"]
    centers            = bundle["cluster_centers"]
    persona_lookup     = bundle["persona_lookup"]
    persona_details    = bundle["persona_details"]
    nat_dummy_cols     = [c for c in model_feature_cols if c.startswith("Nat_")]

    # ── Reconstruct persona_assignments (adds icon / color / email_persona) ──
    archetype_by_name = {a["name"]: a for a in PERSONA_ARCHETYPES}
    persona_assignments: dict[int, dict] = {}
    for cid, pname in persona_lookup.items():
        base = archetype_by_name.get(pname, {
            "name": pname, "icon": "🔍", "color": "#64748B",
            "email_persona": "a guest with a unique behavioural profile",
        }).copy()
        base["description"] = persona_details[cid]["description"]
        base["campaign"]    = persona_details[cid]["campaign"]
        persona_assignments[cid] = base

    # ══════════════════════════════════════════════════════════════════════════
    # PATH A — Real training data embedded in bundle (notebook v1.1.0+)
    # ══════════════════════════════════════════════════════════════════════════
    if "df_clean" in bundle:
        df              = bundle["df_clean"].copy()
        cluster_profile = bundle["cluster_profile"]
        cluster_sizes   = bundle["cluster_sizes"]
        pca_viz_df      = bundle["pca_viz_df"].copy()
        explained       = np.array(bundle["pca_explained"])

        return {
            "cluster_centers":    centers,
            "scaler_mean":        scaler_mean,
            "scaler_scale":       scaler_scale,
            "kmeans":             None,
            "scaler":             None,
            "model_feature_cols": model_feature_cols,
            "nat_dummy_cols":     nat_dummy_cols,
            "top_nats":           nat_cats,
            "df_clean":           df,
            "cluster_profile":    cluster_profile,
            "cluster_sizes":      cluster_sizes,
            "persona_assignments": persona_assignments,
            "persona_lookup":     persona_lookup,
            "pca_viz_df":         pca_viz_df,
            "pca_explained":      explained,
            "metadata":           bundle.get("metadata", {}),
            "_format":            "notebook",
        }

    # ══════════════════════════════════════════════════════════════════════════
    # PATH B — Legacy bundle (v1.0.0): regenerate synthetic data at true scale
    # ══════════════════════════════════════════════════════════════════════════
    n_guests = int(bundle.get("metadata", {}).get("n_training_guests", 2_000))
    df = generate_synthetic_guest_data(n_guests=n_guests, random_state=42)

    for col in CONTINUOUS_FEATURES:
        df = df[df[col] >= 0]
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    df = df.dropna(subset=["Nationality"]).reset_index(drop=True)

    df["Nationality"] = df["Nationality"].where(
        df["Nationality"].isin(nat_cats), other="Other"
    )
    df_encoded = pd.get_dummies(df, columns=["Nationality"], prefix="Nat")
    for col in model_feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    X_array  = df_encoded[model_feature_cols].values.astype(float)
    X_scaled = (X_array - scaler_mean) / scaler_scale

    dists          = np.linalg.norm(X_scaled[:, None, :] - centers[None, :, :], axis=2)
    cluster_labels = np.argmin(dists, axis=1)
    df["Cluster"]  = cluster_labels
    df["Persona"]  = df["Cluster"].map(persona_lookup)

    cluster_profile = df.groupby("Cluster")[CONTINUOUS_FEATURES].mean().round(2)
    cluster_sizes   = df.groupby("Cluster").size().rename("Guest_Count")

    pca        = SklearnPCA(n_components=3, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    pca_viz_df = pd.DataFrame(pca_coords, columns=["PC1", "PC2", "PC3"])
    pca_viz_df["Cluster"]       = df["Cluster"].astype(str)
    pca_viz_df["Persona"]       = df["Persona"]
    pca_viz_df["Guest_ID"]      = df["Guest_ID"]
    pca_viz_df["Age"]           = df["Age"]
    pca_viz_df["Total_Revenue"] = df["Total_Revenue"]
    explained = pca.explained_variance_ratio_

    return {
        "cluster_centers":    centers,
        "scaler_mean":        scaler_mean,
        "scaler_scale":       scaler_scale,
        "kmeans":             None,
        "scaler":             None,
        "model_feature_cols": model_feature_cols,
        "nat_dummy_cols":     nat_dummy_cols,
        "top_nats":           nat_cats,
        "df_clean":           df,
        "cluster_profile":    cluster_profile,
        "cluster_sizes":      cluster_sizes,
        "persona_assignments": persona_assignments,
        "persona_lookup":     persona_lookup,
        "pca_viz_df":         pca_viz_df,
        "pca_explained":      explained,
        "metadata":           bundle.get("metadata", {}),
        "_format":            "notebook",
    }


def _predict_cluster(X_scaled: np.ndarray, artifacts: dict[str, Any]) -> int:
    """
    Predict the cluster id for one pre-scaled feature vector.
    Dispatches to the NumPy nearest-centroid path (notebook bundles) or
    sklearn KMeans.predict() (sklearn/synthetic training path).
    X_scaled must be 1-D for the NumPy path or 2-D (1, n_features) for sklearn.
    """
    if artifacts.get("_format") == "notebook":
        centers   = artifacts["cluster_centers"]
        distances = np.linalg.norm(centers - X_scaled.ravel(), axis=1)
        return int(np.argmin(distances))
    return int(artifacts["kmeans"].predict(X_scaled)[0])


# ─────────────────────────────────────────────────────────────────────────────
# FULL TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def train_and_build_artifacts(df_raw: pd.DataFrame) -> dict[str, Any]:
    """
    Run the complete preprocessing + training pipeline and return an artifacts
    dictionary that the Streamlit views consume.  Also persists to disk so
    subsequent cold starts skip retraining.
    """
    df = df_raw.copy()

    # ── 1. Clean ──────────────────────────────────────────────────────────────
    for col in CONTINUOUS_FEATURES:
        if col in df.columns:
            df = df[df[col] >= 0]
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    df = df.dropna(subset=["Nationality"]).reset_index(drop=True)

    # ── 2. OHE Nationality ────────────────────────────────────────────────────
    top_nats: list[str] = (
        df["Nationality"].value_counts().nlargest(TOP_N_NATIONALITIES).index.tolist()
    )
    df["Nationality"] = df["Nationality"].where(
        df["Nationality"].isin(top_nats), other="Other"
    )
    df_encoded = pd.get_dummies(df, columns=["Nationality"], prefix="Nat")
    nat_dummy_cols = [c for c in df_encoded.columns if c.startswith("Nat_")]
    model_feature_cols = CONTINUOUS_FEATURES + nat_dummy_cols

    # ── 3. Scale ──────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded[model_feature_cols])

    # ── 4. Train K-Means ──────────────────────────────────────────────────────
    kmeans = KMeans(
        n_clusters=OPTIMAL_K, init="k-means++", n_init=10, random_state=42
    )
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # ── 5. Cluster profiles & personas ───────────────────────────────────────
    cluster_profile = df.groupby("Cluster")[CONTINUOUS_FEATURES].mean().round(2)
    cluster_sizes   = df.groupby("Cluster").size().rename("Guest_Count")
    persona_assignments = assign_personas_from_profile(cluster_profile)
    persona_lookup = {cid: info["name"] for cid, info in persona_assignments.items()}
    df["Persona"] = df["Cluster"].map(persona_lookup)

    # ── 6. PCA for 3D visualisation ───────────────────────────────────────────
    pca = PCA(n_components=3, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    pca_viz_df = pd.DataFrame(pca_coords, columns=["PC1", "PC2", "PC3"])
    pca_viz_df["Cluster"]      = df["Cluster"].astype(str)
    pca_viz_df["Persona"]      = df["Persona"]
    pca_viz_df["Guest_ID"]     = df["Guest_ID"]
    pca_viz_df["Age"]          = df["Age"]
    pca_viz_df["Total_Revenue"] = df["Total_Revenue"]
    explained = pca.explained_variance_ratio_

    artifacts: dict[str, Any] = {
        "kmeans":             kmeans,
        "scaler":             scaler,
        "model_feature_cols": model_feature_cols,
        "nat_dummy_cols":     nat_dummy_cols,
        "top_nats":           top_nats,
        "df_clean":           df,
        "cluster_profile":    cluster_profile,
        "cluster_sizes":      cluster_sizes,
        "persona_assignments": persona_assignments,
        "persona_lookup":     persona_lookup,
        "pca_viz_df":         pca_viz_df,
        "pca_explained":      explained,
        "_format":            "sklearn",
    }

    # Persist to disk (best-effort — read-only environments will skip silently)
    try:
        joblib.dump(artifacts, ARTIFACTS_PATH)
    except OSError:
        pass

    return artifacts


# ─────────────────────────────────────────────────────────────────────────────
# ARTIFACT LOADER  — cached so retraining only happens once per session
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔧 Loading segmentation model…")
def load_or_train_artifacts() -> dict[str, Any]:
    """
    Load pre-saved artifacts from disk, inflate them into the full dict the
    Streamlit views need, then fall back to training on 2 000 synthetic guests
    if no valid pkl is found.

    Handles two on-disk formats:
    • **Notebook bundle** (``hotel_guest_segmentation_model.pkl``) — the minimal
      NumPy-only bundle produced by Phase 7 of the training notebook, saved with
      ``joblib.dump()``.  Contains ``cluster_centers``, ``scaler_mean``,
      ``scaler_scale``, ``persona_lookup``, ``persona_details``, etc.
      Inflated by :func:`_inflate_notebook_bundle`.
    • **Full sklearn artifacts dict** — the legacy format saved by this app's own
      :func:`train_and_build_artifacts` (contains ``kmeans``, ``scaler``,
      ``df_clean``, etc.).
    """
    for pkl_path in [ARTIFACTS_PATH, "kmeans_model.pkl"]:
        if not os.path.exists(pkl_path):
            continue
        try:
            saved = joblib.load(pkl_path)
            if not isinstance(saved, dict):
                continue

            # ── Notebook-format minimal bundle ────────────────────────────────
            if _NOTEBOOK_BUNDLE_KEYS.issubset(saved.keys()):
                return _inflate_notebook_bundle(saved)

            # ── Full sklearn artifacts dict ───────────────────────────────────
            if "kmeans" in saved and "df_clean" in saved:
                saved.setdefault("_format", "sklearn")
                return saved

        except Exception:
            pass  # Corrupt or unreadable file — fall through to training

    # ── No valid pkl found → train on synthetic data ──────────────────────────
    df_raw = generate_synthetic_guest_data(n_guests=2_000, random_state=42)
    return train_and_build_artifacts(df_raw)


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING HELPERS  (inference-time, mirrors training logic)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_single_guest(
    age: int,
    lead_time: int,
    revenue: float,
    checkin: int,
    canceled: int,
    nationality: str,
    artifacts: dict[str, Any],
) -> np.ndarray:
    """
    Convert one guest's raw inputs into a scaled feature vector.

    Returns a **1-D array** for the NumPy inference path (notebook bundle) or a
    **(1, n_features) 2-D array** for the sklearn path.  Pass the result directly
    to :func:`_predict_cluster`.
    """
    top_nats           = artifacts["top_nats"]
    model_feature_cols = artifacts["model_feature_cols"]

    nat_bucket = nationality if nationality in top_nats else "Other"
    row = pd.DataFrame([{
        "Age":                age,
        "Average_Lead_Time":  lead_time,
        "Total_Revenue":      revenue,
        "Bookings_Checked_In": checkin,
        "Bookings_Canceled":  canceled,
        "Nationality":        nat_bucket,
    }])
    row_enc = pd.get_dummies(row, columns=["Nationality"], prefix="Nat")

    # Align to the exact column set seen during training
    for col in model_feature_cols:
        if col not in row_enc.columns:
            row_enc[col] = 0
    row_enc = row_enc[model_feature_cols].astype(float)

    if artifacts.get("_format") == "notebook":
        X = row_enc.values[0]  # 1-D for NumPy nearest-centroid
        return (X - artifacts["scaler_mean"]) / artifacts["scaler_scale"]
    return artifacts["scaler"].transform(row_enc)  # 2-D for sklearn


def preprocess_batch(
    df_input: pd.DataFrame, artifacts: dict[str, Any]
) -> np.ndarray:
    """
    Preprocess an arbitrary-length DataFrame of guest records for batch
    cluster prediction.  Fills missing values, buckets rare nationalities, OHE,
    aligns columns, and scales — using the NumPy path for notebook bundles or
    the sklearn scaler for the training-pipeline path.
    """
    top_nats           = artifacts["top_nats"]
    model_feature_cols = artifacts["model_feature_cols"]

    df = df_input.copy()

    for col in CONTINUOUS_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0  # column absent → neutral imputation

    if "Nationality" in df.columns:
        df["Nationality"] = df["Nationality"].where(
            df["Nationality"].isin(top_nats), other="Other"
        )
    else:
        df["Nationality"] = "Other"

    df_enc = pd.get_dummies(df, columns=["Nationality"], prefix="Nat")
    for col in model_feature_cols:
        if col not in df_enc.columns:
            df_enc[col] = 0
    X = df_enc[model_feature_cols].astype(float).values

    if artifacts.get("_format") == "notebook":
        return (X - artifacts["scaler_mean"]) / artifacts["scaler_scale"]
    return artifacts["scaler"].transform(X)


# ─────────────────────────────────────────────────────────────────────────────
# COLOUR MAP HELPER
# ─────────────────────────────────────────────────────────────────────────────
def build_color_map(artifacts: dict[str, Any]) -> dict[str, str]:
    """Return {persona_name: hex_color} for Plotly colour-discrete maps."""
    return {
        info["name"]: info.get("color", "#64748B")
        for info in artifacts["persona_assignments"].values()
    }


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  VIEW 1 — STRATEGIC SEGMENT ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def _render_kpi_cards(artifacts: dict[str, Any]) -> None:
    df              = artifacts["df_clean"]
    cluster_profile = artifacts["cluster_profile"]
    persona_lookup  = artifacts["persona_lookup"]

    total_guests         = len(df)
    top_rev_cluster      = cluster_profile["Total_Revenue"].idxmax()
    top_rev_persona      = persona_lookup[top_rev_cluster]
    top_rev_persona_short = top_rev_persona.split("&")[0].strip()
    avg_lead_time        = df["Average_Lead_Time"].mean()
    avg_revenue          = df["Total_Revenue"].mean()
    cancellation_rate    = df["Bookings_Canceled"].mean() / (
        df["Bookings_Checked_In"].mean() + df["Bookings_Canceled"].mean() + 1e-9
    ) * 100

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Guests in DB",        f"{total_guests:,}",     "Fully segmented"),
        (c2, "Top Revenue Segment",        top_rev_persona_short,   "by avg. spend per guest"),
        (c3, "Avg. Customer Lead Time",    f"{avg_lead_time:.0f} d", "booking advance window"),
        (c4, "Avg. Revenue / Guest",       f"${avg_revenue:,.0f}",  f"Cancellation rate: {cancellation_rate:.1f}%"),
    ]
    for col, label, value, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("<br/>", unsafe_allow_html=True)


def _render_distribution_charts(artifacts: dict[str, Any]) -> None:
    df              = artifacts["df_clean"]
    cluster_profile = artifacts["cluster_profile"]
    persona_lookup  = artifacts["persona_lookup"]
    pca_viz_df      = artifacts["pca_viz_df"]
    explained       = artifacts["pca_explained"]
    color_map       = build_color_map(artifacts)

    tab1, tab2, tab3 = st.tabs(
        ["🌐 3D PCA Cluster Map", "💰 Revenue by Segment", "🥧 Population Breakdown"]
    )

    # ── Tab 1: 3D Scatter ────────────────────────────────────────────────────
    with tab1:
        fig_3d = px.scatter_3d(
            pca_viz_df,
            x="PC1", y="PC2", z="PC3",
            color="Persona",
            hover_data={"Guest_ID": True, "Age": True, "Total_Revenue": ":.2f",
                        "PC1": False, "PC2": False, "PC3": False},
            opacity=0.72,
            color_discrete_map=color_map,
            title="Hotel Guest Segments — 3D PCA Projection",
        )
        fig_3d.update_traces(marker=dict(size=3.5))
        fig_3d.update_layout(
            template="plotly_dark",
            height=540,
            paper_bgcolor="rgba(0,0,0,0)",
            scene=dict(
                xaxis_title=f"PC1 ({explained[0]:.1%} var.)",
                yaxis_title=f"PC2 ({explained[1]:.1%} var.)",
                zaxis_title=f"PC3 ({explained[2]:.1%} var.)",
                bgcolor="rgba(15,23,42,0.85)",
                xaxis=dict(gridcolor="#334155"),
                yaxis=dict(gridcolor="#334155"),
                zaxis=dict(gridcolor="#334155"),
            ),
            legend_title_text="Marketing Persona",
            margin=dict(l=0, r=0, b=0, t=50),
        )
        st.plotly_chart(fig_3d, use_container_width=True)
        st.caption(
            f"PCA captures {explained.sum():.1%} of total variance across "
            f"{len(artifacts['model_feature_cols'])} features in 3 components."
        )

    # ── Tab 2: Revenue Bar ───────────────────────────────────────────────────
    with tab2:
        rev_df = cluster_profile[["Total_Revenue"]].copy()
        rev_df["Persona"]      = rev_df.index.map(persona_lookup)
        rev_df["Guest_Count"]  = artifacts["cluster_sizes"]
        rev_df["Total_Pool"]   = rev_df["Total_Revenue"] * rev_df["Guest_Count"]
        rev_df = rev_df.sort_values("Total_Revenue", ascending=False)

        fig_bar = px.bar(
            rev_df,
            x="Persona",
            y="Total_Revenue",
            color="Persona",
            color_discrete_map=color_map,
            text=rev_df["Total_Revenue"].apply(lambda v: f"${v:,.0f}"),
            title="Average Revenue per Guest by Marketing Segment",
            labels={"Total_Revenue": "Avg. Total Revenue ($)", "Persona": ""},
            custom_data=["Guest_Count", "Total_Pool"],
        )
        fig_bar.update_traces(
            textposition="outside",
            textfont_size=13,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Avg Revenue: $%{y:,.0f}<br>"
                "Guest Count: %{customdata[0]:,}<br>"
                "Revenue Pool: $%{customdata[1]:,.0f}<extra></extra>"
            ),
        )
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=430,
            xaxis_tickangle=-15,
            yaxis=dict(gridcolor="#1E293B"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Tab 3: Population Pie ────────────────────────────────────────────────
    with tab3:
        size_df = df.groupby("Cluster").size().reset_index(name="Count")
        size_df["Persona"] = size_df["Cluster"].map(persona_lookup)

        fig_pie = px.pie(
            size_df,
            names="Persona",
            values="Count",
            color="Persona",
            color_discrete_map=color_map,
            title="Guest Population Distribution by Marketing Persona",
            hole=0.48,
        )
        fig_pie.update_traces(
            textposition="outside",
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>Guests: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=460,
            showlegend=True,
            legend=dict(orientation="v", x=1.02),
        )
        st.plotly_chart(fig_pie, use_container_width=True)


def _render_persona_expanders(artifacts: dict[str, Any]) -> None:
    cluster_profile     = artifacts["cluster_profile"]
    cluster_sizes       = artifacts["cluster_sizes"]
    persona_assignments = artifacts["persona_assignments"]
    df                  = artifacts["df_clean"]
    total               = len(df)

    for cluster_id in sorted(persona_assignments.keys()):
        info   = persona_assignments[cluster_id]
        stats  = cluster_profile.loc[cluster_id]
        size   = int(cluster_sizes.loc[cluster_id])
        share  = 100 * size / total
        color  = info.get("color", "#64748B")
        icon   = info.get("icon", "🔍")
        name   = info["name"]

        with st.expander(
            f"{icon}  **Cluster {cluster_id} — {name}**   ·   {share:.1f}% of guests",
            expanded=False,
        ):
            col_stats, col_gap, col_brief = st.columns([1, 0.08, 1.5])

            with col_stats:
                st.markdown("**📈 Statistical Profile**")
                rows_html = "".join([
                    f'<div class="stat-row">'
                    f'<span class="stat-label">{lbl}</span>'
                    f'<span class="stat-value">{val}</span>'
                    f'</div>'
                    for lbl, val in [
                        ("Segment Size",     f"{size:,} guests"),
                        ("Population Share", f"{share:.1f}%"),
                        ("Avg. Age",         f"{stats['Age']:.0f} years"),
                        ("Avg. Lead Time",   f"{stats['Average_Lead_Time']:.0f} days"),
                        ("Avg. Revenue",     f"${stats['Total_Revenue']:,.0f}"),
                        ("Avg. Check-Ins",   f"{stats['Bookings_Checked_In']:.1f}"),
                        ("Avg. Cancellations", f"{stats['Bookings_Canceled']:.1f}"),
                    ]
                ])
                st.markdown(rows_html, unsafe_allow_html=True)

            with col_brief:
                st.markdown("**📣 Marketing Intelligence Brief**")
                st.markdown(
                    f"""
                    <div style="border-left:4px solid {color}; padding-left:1rem;">
                        <p style="color:#CBD5E1; font-size:0.88rem; margin:0 0 0.9rem 0;">
                            {info['description']}
                        </p>
                        <p style="color:#22D3EE; font-size:0.83rem; margin:0;">
                            <strong>🎯 Recommended Campaign Strategy:</strong><br/>
                            {info['campaign']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def view_strategic_analytics(artifacts: dict[str, Any]) -> None:
    st.title("📊 Strategic Segment Analytics")
    st.caption(
        "Executive summary of your hotel's guest segmentation intelligence — "
        "K-Means (K=4) trained on behavioural + demographic features."
    )
    st.markdown("---")

    st.markdown("### 🔢 Key Performance Indicators")
    _render_kpi_cards(artifacts)

    st.markdown("### 🗺️ Interactive Cluster Visualisation")
    _render_distribution_charts(artifacts)

    st.markdown("---")
    st.markdown("### 🃏 Dynamic Marketing Persona Cards")
    st.caption("Expand each card to see statistical averages and a curated marketing brief.")
    _render_persona_expanders(artifacts)


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  VIEW 2 — SINGLE GUEST INFERENCE
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def _render_ai_email(
    persona_name: str,
    age: int,
    nationality: str,
    revenue: float,
    info: dict,
) -> None:
    """
    Attempts a real call to the Anthropic Claude API.
    Falls back to a hand-crafted persona-aware template if the SDK is absent
    or the API call fails.
    """
    st.markdown("---")
    st.markdown("### ✉️ AI-Generated Marketing Email Copy")

    color = info.get("color", "#7C3AED")

    # ── Attempt live API call ─────────────────────────────────────────────────
    try:
        import anthropic  # noqa: PLC0415

        client = anthropic.Anthropic()
        prompt = f"""You are an expert hotel marketing copywriter working for The Grand Horizon Hotel.
Write a personalized marketing email for the following guest profile:

Guest Profile:
- Age: {age}
- Nationality: {nationality}
- Total Lifetime Revenue: ${revenue:,.2f}
- Marketing Persona: {persona_name}
- Persona Description: {info.get('email_persona', '')}
- Recommended Campaign Focus: {info.get('campaign', '')}

Output exactly in this format (no extra commentary):
Subject: <compelling subject line>

<personalized greeting>,

<paragraph 1: hook tied to their persona and past spend>

<paragraph 2: specific offer or benefit aligned with their campaign recommendation>

<paragraph 3: urgency / social proof / CTA>

<warm sign-off>,
The Grand Horizon Hotel — Guest Relations Team

Keep the total body under 230 words. Make it feel genuinely personal, warm, and human."""

        with st.spinner("🤖 Calling Claude API to generate personalised email copy…"):
            message = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=700,
                messages=[{"role": "user", "content": prompt}],
            )
        raw_text = message.content[0].text.strip()

        # Parse subject vs body
        lines = raw_text.split("\n")
        subject = ""
        body_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.lower().startswith("subject:"):
                subject = stripped[len("subject:"):].strip()
            else:
                body_lines.append(line)
        body = "\n".join(body_lines).strip()

        st.markdown(
            f"""
            <div class="email-mockup">
                <div class="email-header-block">
                    <div class="email-meta-label">FROM</div>
                    <div style="color:#E2E8F0; margin-bottom:0.6rem; font-family:'Inter',sans-serif;">
                        The Grand Horizon Hotel &lt;marketing@grandhorizon.com&gt;
                    </div>
                    <div class="email-meta-label">SUBJECT</div>
                    <div style="color:{color}; font-weight:700; font-size:1.05rem; font-family:'Inter',sans-serif;">
                        {subject}
                    </div>
                </div>
                <div style="white-space:pre-wrap; font-size:0.92rem; line-height:1.85;">{body}</div>
                <div class="email-footer">
                    ✅ Live output · Model: claude-sonnet-4-6 · Persona: <em>{persona_name}</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return  # success — skip fallback

    except ImportError:
        st.info(
            "💡 **Anthropic SDK not installed.** "
            "Run `pip install anthropic` and set `ANTHROPIC_API_KEY` to enable live generation. "
            "Displaying a persona-aware simulated output below.",
            icon="🤖",
        )
    except Exception as exc:
        st.warning(
            f"⚠️ API call unavailable ({type(exc).__name__}). "
            "Displaying persona-aware simulated output below.",
        )

    # ── Fallback: curated persona-matched template ─────────────────────────────
    TEMPLATES: dict[str, dict[str, str]] = {
        "High-Value Senior Loyalists": {
            "subject": f"Your Exclusive VIP Access Awaits, Valued Guest from {nationality}",
            "body": f"""Dear Valued Guest,

As one of our most treasured returning guests — with a lifetime of experiences and ${revenue:,.0f} in shared memories at The Grand Horizon — we wanted to reach out personally to let you know: your loyalty means everything to us.

This season, we've curated something special exclusively for guests like you. Enjoy complimentary early check-in, a dedicated concierge to attend to every detail of your stay, and a complimentary suite upgrade on bookings confirmed this month. Our team remembers the details that matter — and we are committed to exceeding your expectations every single time.

Simply reply to this email or call your dedicated VIP line to confirm your next visit. We look forward to welcoming you home.

Warmly,""",
        },
        "Family & Leisure Forward-Planners": {
            "subject": "🌟 Early Bird Exclusive: 25% Off Your Next Family Escape",
            "body": f"""Dear Guest,

Summer holidays arrive faster than we expect — and we know you love planning the perfect family getaway well in advance. That's exactly why you're among the very first to hear about our Early Bird Family Package.

Book your stay 90+ days ahead and enjoy 25% off our family suites, a complimentary kids' welcome gift, daily breakfast for the whole family, and a curated activity itinerary crafted by our concierge team. Your ${revenue:,.0f} in past experiences tells us you know how to choose quality — and this offer delivers exactly that.

Spots for peak season are filling quickly. Secure your dates today and rest easy knowing the holiday of a lifetime is already taken care of.

Warmly,""",
        },
        "Young Budget-Conscious Explorers": {
            "subject": "⚡ 48-Hour Flash Deal — Rooms from $49/Night, Exclusively for You",
            "body": f"""Hey Explorer,

We know you're always on the lookout for your next great adventure — and we've got something you'll love. For the next 48 hours ONLY, we're unlocking our lowest-ever rates: starting from just $49 per night, exclusively through this link.

These are non-refundable rates and won't appear on any third-party booking platform. Lock them in now and skip the comparison-shopping — our rooftop bar, lightning-fast WiFi, and prime city-centre location make this a no-brainer. Plus, guests who book direct get a complimentary city map and welcome cocktail on arrival.

Click the button before the clock runs out. Adventure waits for no one.

See you soon,""",
        },
        "International Business Professionals": {
            "subject": "Your Corporate Rate is Ready — Fast, Reliable, and Rewarding",
            "body": f"""Dear Business Traveler,

We understand that your time is your most valuable asset — and The Grand Horizon is built around that reality. With ${revenue:,.0f} in stays across your history with us, you've experienced firsthand what a seamless corporate experience feels like.

We're pleased to offer you our exclusive Business Rate Plan: guaranteed room availability with 24-hour advance notice, express 3-minute digital check-in/check-out, dedicated high-speed fibre WiFi, and double loyalty points on every qualifying stay. Our executive floor quiet zone and 24/7 business centre are ready when your schedule demands it.

Register your company profile today — your next booking takes under 60 seconds. We'll handle every detail from there.

Professionally yours,""",
        },
    }

    template = TEMPLATES.get(
        persona_name,
        {
            "subject": f"An Exclusive Offer Crafted Just for You, Guest from {nationality}",
            "body": (
                f"Dear Guest,\n\nThank you for your loyalty and your ${revenue:,.0f} "
                "in stays with us. We have a special offer reserved for guests of your profile.\n\n"
                "Contact us today to learn more.\n\nWarmly,"
            ),
        },
    )

    st.markdown(
        f"""
        <div class="email-mockup">
            <div class="email-header-block">
                <div class="email-meta-label">FROM</div>
                <div style="color:#E2E8F0; margin-bottom:0.6rem; font-family:'Inter',sans-serif;">
                    The Grand Horizon Hotel &lt;marketing@grandhorizon.com&gt;
                </div>
                <div class="email-meta-label">SUBJECT</div>
                <div style="color:{color}; font-weight:700; font-size:1.05rem; font-family:'Inter',sans-serif;">
                    {template['subject']}
                </div>
            </div>
            <div style="white-space:pre-wrap; font-size:0.92rem; line-height:1.85;">
{template['body']}
<br/>The Grand Horizon Hotel — Guest Relations Team
            </div>
            <div class="email-footer">
                📝 Simulated output — set <code>ANTHROPIC_API_KEY</code> env var to enable live generation ·
                Persona: <em>{persona_name}</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def view_single_inference(artifacts: dict[str, Any]) -> None:
    st.title("🎯 Single Guest Inference")
    st.caption(
        "Manually enter a guest's attributes to predict their marketing segment "
        "and generate a personalised campaign strategy."
    )
    st.markdown("---")

    persona_assignments = artifacts["persona_assignments"]
    persona_lookup      = artifacts["persona_lookup"]
    top_nats            = artifacts["top_nats"]
    nat_options         = sorted(top_nats) + (["Other"] if "Other" not in top_nats else [])

    # ── Input Form ────────────────────────────────────────────────────────────
    with st.form("guest_profiler_form", clear_on_submit=False):
        st.markdown("#### 📋 Guest Attribute Input")
        col_a, col_b = st.columns(2, gap="large")

        with col_a:
            age = st.slider(
                "Age",
                min_value=18, max_value=90, value=38, step=1,
                help="Guest's age in years.",
            )
            lead_time = st.number_input(
                "Average Lead Time (days)",
                min_value=0, max_value=365, value=30, step=1,
                help="Days between booking date and check-in date.",
            )
            revenue = st.number_input(
                "Total Revenue Spent ($)",
                min_value=0.0, max_value=25_000.0, value=900.0, step=50.0,
                format="%.2f",
                help="Cumulative revenue this guest has generated.",
            )

        with col_b:
            checkin = st.slider(
                "Bookings Checked In",
                min_value=0, max_value=30, value=3, step=1,
                help="Number of completed stays in the hotel.",
            )
            canceled = st.slider(
                "Bookings Canceled",
                min_value=0, max_value=20, value=1, step=1,
                help="Number of bookings cancelled by this guest.",
            )
            nationality = st.selectbox(
                "Nationality",
                options=nat_options,
                index=0,
                help="Guest's country of origin.",
            )

        submitted = st.form_submit_button(
            "🔍 Profile This Guest",
            type="primary",
            use_container_width=True,
        )

    # ── Prediction & Display ──────────────────────────────────────────────────
    if submitted:
        try:
            X_vec      = preprocess_single_guest(
                age, int(lead_time), revenue, checkin, canceled, nationality, artifacts
            )
            cluster_id   = _predict_cluster(X_vec, artifacts)
            persona_name = persona_lookup[cluster_id]
            info         = persona_assignments[cluster_id]
            color        = info.get("color", "#7C3AED")
            icon         = info.get("icon", "🔍")

            st.markdown("---")
            st.markdown("### 🏷️ Segmentation Result")

            left, right = st.columns([1, 1.6], gap="large")

            with left:
                st.markdown(
                    f"""
                    <div class="result-card" style="border-color:{color};">
                        <div style="font-size:3.5rem; margin-bottom:0.3rem;">{icon}</div>
                        <div class="result-persona-label">Assigned Marketing Segment</div>
                        <div class="result-persona-name" style="color:{color};">{persona_name}</div>
                        <div>
                            <span class="cluster-badge" style="background:{color};">
                                Cluster {cluster_id}
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with right:
                st.success(f"✅ Guest profiled as **{persona_name}**", icon="🎯")
                st.markdown(
                    f"""
                    **Guest Snapshot:**
                    - 🎂 Age: **{age}** · 🌍 Nationality: **{nationality}**
                    - 📅 Lead Time: **{int(lead_time)} days**
                    - 💰 Revenue: **${revenue:,.2f}**
                    - ✅ Check-Ins: **{checkin}** · ❌ Cancellations: **{canceled}**

                    **Segment Intelligence:**
                    {info['description']}

                    **🎯 Recommended Campaign Action:**
                    {info['campaign']}
                    """
                )

            # Store for email button
            st.session_state["last_profile"] = {
                "age": age, "nationality": nationality, "revenue": revenue,
                "persona_name": persona_name, "info": info,
                "cluster_id": cluster_id,
            }

        except Exception as exc:
            st.error(f"❌ Prediction failed: {exc}")
            return

    # ── AI Email Button (lives outside the form) ──────────────────────────────
    if "last_profile" in st.session_state:
        st.markdown("---")
        if st.button(
            "✉️ Generate Targeted AI Marketing Email Copy",
            type="secondary",
            use_container_width=True,
            help="Uses the Anthropic Claude API (claude-sonnet-4-6) to write a personalised "
                 "email for this guest's marketing persona.",
        ):
            p = st.session_state["last_profile"]
            _render_ai_email(
                p["persona_name"], p["age"], p["nationality"], p["revenue"], p["info"]
            )


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  VIEW 3 — BATCH INFERENCE
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def view_batch_inference(artifacts: dict[str, Any]) -> None:
    st.title("📦 Batch Inference — Bulk CSV Tagging Pipeline")
    st.caption(
        "Upload a CSV of unsegmented guests. The pipeline preprocesses, scales, "
        "and predicts a marketing persona for every row in seconds."
    )
    st.markdown("---")

    persona_lookup = artifacts["persona_lookup"]
    color_map      = build_color_map(artifacts)

    # ── Format guide & sample download ───────────────────────────────────────
    with st.expander("📋 Expected CSV Format & Column Reference", expanded=False):
        st.markdown(
            """
            Your CSV must contain these columns *(names are case-sensitive)*:

            | Column | Type | Description |
            |---|---|---|
            | `Age` | int | Guest age in years (18–90) |
            | `Average_Lead_Time` | int | Days between booking and check-in |
            | `Total_Revenue` | float | Cumulative spend in USD |
            | `Bookings_Checked_In` | int | Number of completed stays |
            | `Bookings_Canceled` | int | Number of cancelled bookings |
            | `Nationality` | str | Country name, e.g. `"Germany"` |
            | `Guest_ID` *(optional)* | str | Your internal identifier |

            > **Note:** Extra columns are ignored and preserved in the output.
            """
        )
        sample = pd.DataFrame({
            "Guest_ID":            ["GST-000001", "GST-000002", "GST-000003", "GST-000004"],
            "Age":                 [63, 22, 42, 46],
            "Nationality":         ["Portugal", "Brazil", "Germany", "France"],
            "Average_Lead_Time":   [11, 102, 7, 148],
            "Total_Revenue":       [1920.00, 295.00, 1185.00, 680.00],
            "Bookings_Checked_In": [10, 2, 6, 3],
            "Bookings_Canceled":   [0, 3, 0, 1],
        })
        st.dataframe(sample, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Sample CSV Template",
            data=sample.to_csv(index=False).encode("utf-8"),
            file_name="sample_guests_template.csv",
            mime="text/csv",
        )

    # ── File Uploader ─────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Drop your guest CSV here or click to browse",
        type=["csv"],
        help="Accepts UTF-8 encoded CSV files. Max 200 MB.",
        label_visibility="visible",
    )

    if uploaded is None:
        st.info("👆 Upload a CSV file above to begin batch segmentation.")
        return

    # ── Read & validate ───────────────────────────────────────────────────────
    try:
        df_input = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"❌ Could not parse CSV: {exc}")
        return

    missing_cols = [c for c in CONTINUOUS_FEATURES if c not in df_input.columns]
    if missing_cols:
        st.error(
            f"❌ The uploaded file is missing required columns: "
            f"`{'`, `'.join(missing_cols)}`"
        )
        return

    st.markdown(
        f"**Detected:** `{uploaded.name}` — "
        f"**{len(df_input):,}** rows × **{len(df_input.columns)}** columns"
    )

    # ── Run pipeline ──────────────────────────────────────────────────────────
    try:
        with st.spinner(
            f"⚙️ Running segmentation pipeline on {len(df_input):,} guests…"
        ):
            X_batch = preprocess_batch(df_input, artifacts)
            if artifacts.get("_format") == "notebook":
                centers        = artifacts["cluster_centers"]
                dists          = np.linalg.norm(
                    X_batch[:, None, :] - centers[None, :, :], axis=2
                )
                cluster_labels = np.argmin(dists, axis=1)
            else:
                cluster_labels = artifacts["kmeans"].predict(X_batch)

        df_output = df_input.copy()
        df_output["Predicted_Cluster"]      = cluster_labels
        df_output["Assigned_Marketing_Persona"] = [
            persona_lookup.get(c, "Unknown") for c in cluster_labels
        ]

    except Exception as exc:
        st.error(f"❌ Pipeline failed: {exc}")
        st.exception(exc)
        return

    # ── Summary stats ─────────────────────────────────────────────────────────
    n_segs = df_output["Predicted_Cluster"].nunique()
    st.success(
        f"✅ Successfully tagged **{len(df_output):,}** guests "
        f"across **{n_segs}** segment{'s' if n_segs != 1 else ''}."
    )

    st.markdown("#### 📊 Batch Segmentation Summary")
    summary_cols = st.columns([1.6, 1], gap="large")

    with summary_cols[0]:
        summary = (
            df_output["Assigned_Marketing_Persona"]
            .value_counts()
            .reset_index()
            .rename(columns={"Assigned_Marketing_Persona": "Persona", "count": "Count"})
        )
        summary["Share (%)"] = (summary["Count"] / len(df_output) * 100).round(1)

        fig_batch = px.bar(
            summary,
            x="Persona", y="Count",
            color="Persona",
            color_discrete_map=color_map,
            text="Count",
            title="Predicted Segment Distribution",
        )
        fig_batch.update_traces(textposition="outside", textfont_size=12)
        fig_batch.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=380,
            xaxis_tickangle=-12,
            yaxis=dict(gridcolor="#1E293B"),
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_batch, use_container_width=True)

    with summary_cols[1]:
        st.markdown("**Segment Counts**")
        st.dataframe(
            summary.rename(columns={"Count": "Guests", "Share (%)": "Share %"}),
            use_container_width=True,
            hide_index=True,
            height=280,
        )

    # ── Tagged data preview ───────────────────────────────────────────────────
    st.markdown("#### 👁️ Preview — Tagged Guest Records")

    # Build a sensible column display order
    priority_cols = (
        (["Guest_ID"] if "Guest_ID" in df_output.columns else [])
        + CONTINUOUS_FEATURES
        + (["Nationality"] if "Nationality" in df_output.columns else [])
        + ["Predicted_Cluster", "Assigned_Marketing_Persona"]
    )
    extra_cols = [c for c in df_output.columns if c not in priority_cols]
    display_cols = priority_cols + extra_cols

    st.dataframe(
        df_output[display_cols].head(100),
        use_container_width=True,
        height=420,
        hide_index=True,
    )
    if len(df_output) > 100:
        st.caption(f"Previewing first 100 of {len(df_output):,} rows.")

    # ── Export ────────────────────────────────────────────────────────────────
    st.markdown("#### 💾 Export Fully Tagged Dataset")

    csv_bytes = df_output[display_cols].to_csv(index=False).encode("utf-8")
    original  = os.path.splitext(uploaded.name)[0]

    st.download_button(
        label="⬇️  Download Tagged CSV",
        data=csv_bytes,
        file_name=f"{original}_segmented.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
        help="Downloads the full dataset with Predicted_Cluster and "
             "Assigned_Marketing_Persona columns appended.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar(artifacts: dict[str, Any]) -> str:
    with st.sidebar:
        # ── Branding ──────────────────────────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding:1.5rem 0 1rem;">
                <div style="font-size:2.8rem;">🏨</div>
                <div style="font-size:1.1rem; font-weight:700; color:#F1F5F9; margin-top:0.5rem;">
                    Hotel Segmentation Engine
                </div>
                <div style="font-size:0.72rem; color:#475569; margin-top:0.2rem;">
                    Marketing Intelligence Dashboard
                </div>
            </div>
            <hr style="border:none; border-top:1px solid #334155; margin:0.5rem 0 1.25rem;"/>
            """,
            unsafe_allow_html=True,
        )

        # ── Navigation ────────────────────────────────────────────────────────
        view = st.radio(
            "Navigation",
            options=[
                "📊 Strategic Segment Analytics",
                "🎯 Single Guest Inference",
                "📦 Batch Inference",
            ],
            label_visibility="collapsed",
        )

        st.markdown(
            "<hr style='border:none; border-top:1px solid #334155; margin:1.25rem 0;'/>",
            unsafe_allow_html=True,
        )

        # ── Model metadata panel ──────────────────────────────────────────────
        df     = artifacts["df_clean"]

        st.markdown(
            """<div style="font-size:0.78rem; font-weight:600; color:#94A3B8;
                          text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.6rem;">
                ⚙️ Model Metadata
               </div>""",
            unsafe_allow_html=True,
        )

        is_notebook = artifacts.get("_format") == "notebook"
        meta        = artifacts.get("metadata", {})

        if is_notebook:
            meta_rows = [
                ("Algorithm",    "K-Means (PyTorch GPU)"),
                ("K (Clusters)", str(artifacts["cluster_centers"].shape[0])),
                ("Training Set", f"{meta.get('n_training_guests', len(df)):,} guests"),
                ("Feature Dim.", str(len(artifacts["model_feature_cols"]))),
                ("Backend",      meta.get("training_backend", "PyTorch").split(" on ")[-1]),
                ("Bundle",       "Notebook (NumPy-only)"),
            ]
        else:
            kmeans = artifacts["kmeans"]
            meta_rows = [
                ("Algorithm",     "K-Means (k-means++)"),
                ("K (Clusters)",  str(kmeans.n_clusters)),
                ("Training Set",  f"{len(df):,} guests"),
                ("Feature Dim.",  str(len(artifacts["model_feature_cols"]))),
                ("Inertia",       f"{kmeans.inertia_:,.0f}"),
                ("Init Strategy", "k-means++  · n_init=10"),
            ]
        rows_html = "".join(
            f'<div style="display:flex;justify-content:space-between;'
            f'padding:0.3rem 0;border-bottom:1px solid #1E293B;font-size:0.78rem;">'
            f'<span style="color:#64748B;">{k}</span>'
            f'<span style="color:#CBD5E1;font-weight:500;">{v}</span></div>'
            for k, v in meta_rows
        )
        st.markdown(rows_html, unsafe_allow_html=True)

        st.markdown(
            "<hr style='border:none; border-top:1px solid #334155; margin:1.25rem 0;'/>",
            unsafe_allow_html=True,
        )

        # ── Persona quick-reference ───────────────────────────────────────────
        st.markdown(
            """<div style="font-size:0.78rem; font-weight:600; color:#94A3B8;
                          text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.6rem;">
                🏷️ Persona Map
               </div>""",
            unsafe_allow_html=True,
        )
        for cid, info in sorted(artifacts["persona_assignments"].items()):
            color = info.get("color", "#64748B")
            icon  = info.get("icon", "●")
            st.markdown(
                f'<div style="font-size:0.78rem; color:#CBD5E1; margin:0.25rem 0;">'
                f'<span style="color:{color}; margin-right:0.4rem;">{icon}</span>'
                f'<span style="color:#64748B;">C{cid}·</span> {info["name"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            "<hr style='border:none; border-top:1px solid #334155; margin:1.25rem 0;'/>",
            unsafe_allow_html=True,
        )

        # ── Footer ────────────────────────────────────────────────────────────
        st.markdown(
            """
            <div style="font-size:0.68rem; color:#334155; text-align:center; line-height:1.9;">
                Portfolio Project · Senior ML Engineer<br/>
                K-Means + PCA · scikit-learn · Plotly<br/>
                Streamlit · Anthropic Claude API
            </div>
            """,
            unsafe_allow_html=True,
        )

    return str(view)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    inject_custom_css()

    # Load (or train) all ML artifacts once per session
    artifacts = load_or_train_artifacts()

    # Sidebar handles navigation and returns the selected view string
    view = render_sidebar(artifacts)

    # Route to the appropriate view
    if view == "📊 Strategic Segment Analytics":
        view_strategic_analytics(artifacts)
    elif view == "🎯 Single Guest Inference":
        view_single_inference(artifacts)
    elif view == "📦 Batch Inference":
        view_batch_inference(artifacts)
    else:
        st.error("Unknown view selected. Please use the sidebar navigation.")


if __name__ == "__main__":
    main()
