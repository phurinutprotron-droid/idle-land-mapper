"""Module A — Land Behavioral Intelligence (Idle Land Mapper 6.0).

Analyzes multi-temporal satellite behavior (2023–2026) to characterize land-use trajectories,
seasonal vegetation patterns, temporal consistency, and parcel-level epistemic uncertainty.

Scientific & Legal Safeguard:
- Outputs strictly represent behavioral remote-sensing indicators requiring independent
  ground verification. Never infers illegal intent or tax evasion from satellite imagery.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd


def classify_behavioral_trajectory(row: pd.Series) -> str:
    """Assign an interpretable multi-temporal land behavioral trajectory."""
    lc = str(row.get("land_cover_group", ""))
    ndvi = float(row.get("ndvi_mean", 0.0))
    change = float(row.get("ndvi_temporal_change", 0.0))
    seas = abs(float(row.get("ndvi_seasonal_delta", 0.0)))
    persist = float(row.get("veg_persistence_ratio", 0.0))
    tree_pct = float(row.get("core_tree_canopy_pct", 0.0))
    water_scl = float(row.get("water_scl_ratio", 0.0))

    if lc == "water_wetland" or water_scl >= 0.40:
        return "Water / Wetland"
    if lc == "built_up_urban" or (ndvi < 0.20 and float(row.get("core_built_pct", 0.0)) >= 50.0):
        return "Impervious Built-Up"
    if tree_pct >= 55.0 and persist >= 0.80 and abs(change) < 0.12:
        return "Stable Dense Canopy"
    if change >= 0.12:
        return "Recent Green-Up Transition"
    if change <= -0.12:
        return "Vegetation Loss / Clearing"
    if seas >= 0.10 or float(row.get("harmonic_amp1", 0.0)) >= 0.09:
        return "Seasonal / Cultivated Dynamics"
    if lc in ("underutilized_shrub_grass", "underutilized_bare") or (0.18 <= ndvi <= 0.48 and tree_pct < 35.0):
        return "Persistent Underutilized / Transitional"
    return "Mixed Peri-Urban Vegetation"


def compute_behavioral_intelligence(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Module A Land Behavioral Signature, consistency, underutilization score & uncertainty."""
    out = df.copy()

    # 1. Trajectory classification
    out["behavioral_trajectory"] = out.apply(classify_behavioral_trajectory, axis=1)

    # 2. Land-use consistency score (0-1): combines WorldCover purity, temporal stability & harmonic fit
    purity = out["esa_wc_purity"].astype(float).clip(0.0, 1.0)
    h_rmse = out["harmonic_rmse"].astype(float).fillna(0.15).clip(0.0, 0.5)
    temp_change = out["ndvi_temporal_change"].astype(float).abs().clip(0.0, 0.5)
    consistency = (
        0.40 * purity
        + 0.35 * (1.0 / (1.0 + 4.0 * h_rmse))
        + 0.25 * (1.0 - np.clip(temp_change / 0.30, 0.0, 1.0))
    )
    out["land_use_consistency"] = np.round(np.clip(consistency, 0.0, 1.0), 3)

    # 3. Seasonal vegetation regularity index (0-1)
    amp1 = out["harmonic_amp1"].astype(float).fillna(0.0)
    seas_delta = out["ndvi_seasonal_delta"].astype(float).abs().fillna(0.0)
    out["seasonal_regularity_idx"] = np.round(
        np.clip(0.60 * np.clip(amp1 / 0.18, 0.0, 1.0) + 0.40 * np.clip(seas_delta / 0.20, 0.0, 1.0), 0.0, 1.0),
        3,
    )

    # 4. Underutilization behavioral indicator (0-100) — non-accusatory screening metric
    # High when: urban-fringe context + bare/grass/sparse cover + low tree canopy + low moisture + low active cultivation
    grass_bare = out["core_grass_bare_pct"].astype(float) / 100.0
    tree_deficit = 1.0 - (out["core_tree_canopy_pct"].astype(float) / 100.0)
    built_ctx = out["surrounding_built_500m_pct"].astype(float) / 100.0
    ndmi_deficit = np.clip((0.15 - out["ndmi_mean"].astype(float)) / 0.35, 0.0, 1.0)
    low_veg = out["veg_low_months_ratio"].astype(float).clip(0.0, 1.0)
    soil_gap = np.clip((out["soil_exposure_gap"].astype(float) - 0.10) / 0.18, 0.0, 1.0)

    is_not_water_or_core_built = (
        (out["land_cover_group"] != "water_wetland") & (out["core_built_pct"].astype(float) < 65.0)
    ).astype(float)

    raw_underutil = (
        0.30 * grass_bare
        + 0.22 * tree_deficit
        + 0.18 * built_ctx
        + 0.12 * ndmi_deficit
        + 0.10 * low_veg
        + 0.08 * soil_gap
    ) * 100.0 * is_not_water_or_core_built

    out["underutilization_score"] = np.round(np.clip(raw_underutil, 0.0, 100.0), 1)
    out["is_candidate_underutilized"] = (
        (out["land_cover_group"].isin(["underutilized_shrub_grass", "underutilized_bare", "cropland_periurban"]))
        | ((out["underutilization_score"] >= 45.0) & (out["core_built_pct"] < 55.0) & (out["land_cover_group"] != "water_wetland"))
    )

    # 5. Parcel-level observation & behavioral uncertainty (0-1, lower = more reliable)
    n_s2 = out["n_s2_scenes"].astype(float).clip(1.0, 16.0)
    n_lst = out["n_lst_scenes"].astype(float).clip(1.0, 12.0)
    obs_unc = 0.5 * (1.0 - n_s2 / 16.0) + 0.5 * (1.0 - n_lst / 12.0)
    mixed_px_unc = 1.0 - purity
    temporal_unc = np.clip(out["ndvi_std"].astype(float) / 0.30, 0.0, 1.0) * 0.4 + np.clip(h_rmse / 0.25, 0.0, 1.0) * 0.6
    out["behavioral_uncertainty"] = np.round(
        np.clip(0.35 * obs_unc + 0.35 * mixed_px_unc + 0.30 * temporal_unc, 0.05, 0.95),
        3,
    )

    return out


def summarize_behavioral_cohorts(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produce summary tables by behavioral trajectory and by district."""
    by_traj = (
        df.groupby("behavioral_trajectory")
        .agg(
            sites=("site_id", "count"),
            mean_ndvi=("ndvi_mean", "mean"),
            mean_lst_c=("lst_mean_c", "mean"),
            mean_underutil=("underutilization_score", "mean"),
            mean_uncertainty=("behavioral_uncertainty", "mean"),
        )
        .round(3)
        .reset_index()
        .sort_values("sites", ascending=False)
    )
    by_dist = (
        df.groupby("district")
        .agg(
            sites=("site_id", "count"),
            candidate_sites=("is_candidate_underutilized", "sum"),
            mean_ndvi=("ndvi_mean", "mean"),
            mean_lst_c=("lst_mean_c", "mean"),
            mean_uhi_c=("uhi_intensity_c", "mean"),
            mean_surr_built=("surrounding_built_500m_pct", "mean"),
        )
        .round(2)
        .reset_index()
    )
    return by_traj, by_dist
