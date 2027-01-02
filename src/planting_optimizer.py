"""Module E — Physical Plantability, Cooling-Spillover Physics, Carbon Co-Benefit & Submodular Optimizer.

Transforms Idle Land Mapper 6.0 from a passive heat-mapping tool into a prescriptive
Spatial Optimization AI that answers:
  1. "Can we ACTUALLY plant here?" (Physical Plantability Filter from 10m WorldCover + NDMI + DEM)
  2. "How far does the cooling spread to surrounding residents?" (Exponential Cooling Spillover Kernel,
     Doick et al., 2014, DOI: 10.1016/j.scitotenv.2014.06.048; InVEST Urban Cooling)
  3. "How much CO2e/yr will it sequester?" (IPCC AFOLU & Thailand TGO T-VER-S-TOOL-01-01 conservative
     tropical urban forestry rates: 3.5–13.0 tCO2e/ha/yr with 15% urban mortality/pruning buffer)
  4. "Which K sites planted TOGETHER maximize wide-area cooling + carbon without redundant overlap?"
     (Monotone Submodular Set-Function Maximization via Lazy-Greedy Optimizer with (1 - 1/e)
     approximation guarantee, Nemhauser et al., 1978, DOI: 10.1007/BF01588971)

Supports BOTH:
  - City 500m x 500m grids (25 ha/cell, cooling decay length L_c = 350–900 m)
  - All-Thailand 5km x 5km grid (2,500 ha/cell, regional cooling spillover L_c = 3.5–8.5 km)
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Conservative Thailand Urban Forestry / TGO T-VER / IPCC AFOLU Sequestration Rates (tCO2e / ha / yr)
# Literature verified range for Thai urban green spaces: 3.5 - 13.0 tCO2e/ha/yr.
CARBON_RATE_TCO2_HA_YR: Dict[str, Tuple[float, float, float]] = {
    # typology: (low, mean, high) tCO2e / ha / yr
    "Urban Woodland / Pocket Forest": (7.5, 10.5, 13.0),
    "15-Min Community Pocket Park": (5.0, 7.5, 10.5),
    "Peri-Urban Agroforestry Belt": (4.5, 6.8, 9.5),
    "Urban Street-Tree Corridor": (3.5, 5.2, 7.5),
    "Not Recommended (Unplantable / Protect Existing)": (0.0, 0.0, 0.0),
}

TYPOLOGY_TH: Dict[str, str] = {
    "Urban Woodland / Pocket Forest": "ป่าชุมชน / ป่านิเวศขนาดเล็ก (Miyawaki)",
    "15-Min Community Pocket Park": "สวนสาธารณะ 15 นาที (Pocket Park)",
    "Peri-Urban Agroforestry Belt": "แนวกันชนวนเกษตรชานเมือง (Agroforestry)",
    "Urban Street-Tree Corridor": "แนวไม้ยืนต้นริมทางและซอยเมือง (Street Trees)",
    "Not Recommended (Unplantable / Protect Existing)": "ไม่แนะนำให้ปลูก (แหล่งน้ำ / ป่าเดิม / พื้นที่ปลูกไม่ได้)",
}


def _get_col(df: pd.DataFrame, candidates: List[str], default: float = 0.0) -> np.ndarray:
    for c in candidates:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            med = float(s.median()) if s.notna().any() else default
            return s.fillna(med).to_numpy(dtype=np.float64)
    return np.full(len(df), default, dtype=np.float64)


def get_non_overlapping_cell_pop(df: pd.DataFrame, scale: str = "500m") -> np.ndarray:
    """Return non-overlapping population per grid cell.

    - At 500m x 500m (cell area = 0.25 km²): `pop_within_500m` measures population inside a
      500m-radius circle (area = pi * 0.5^2 = 0.7854 km²). Dividing by pi converts circular
      buffer counts into non-overlapping cell estimates (density * 0.25 km²), eliminating
      the pi ≈ 3.1416x spatial overlap double-counting when summing across adjacent cells.
    - At 5km x 5km (cell area = 25 km²): uses `pop_density_est_km2 * 25.0`.
    """
    if scale == "500m":
        return _get_col(df, ["pop_within_500m"], 250.0) / np.pi
    return _get_col(df, ["pop_density_est_km2"], 120.0) * 25.0


def compute_plantability_and_carbon(
    df: pd.DataFrame, scale: str = "500m"
) -> pd.DataFrame:
    """Compute physical plantable area (ha), ecological survival score, planting typology,
    and conservative IPCC/TGO carbon sequestration (tCO2e/yr) for every cell.

    Parameters
    ----------
    df : DataFrame
        Grid dataframe (500m city grid or 5km national grid).
    scale : {'500m', '5km'}
        Spatial resolution of grid cells (500m -> 25 ha/cell; 5km -> 2,500 ha/cell).
    """
    out = df.copy().reset_index(drop=True)
    cell_area_ha = 25.0 if scale == "500m" else 2500.0
    # At 5km national scale, realistically only a targeted urban/fringe corridor fraction (cap 15% of cell = 375 ha)
    # is feasible for municipal greening intervention per cell; at 500m scale, up to 75% of open unpaved lot (18.75 ha).
    max_feasible_frac = 0.75 if scale == "500m" else 0.15

    tree_pct = _get_col(out, ["core_tree_canopy_pct", "tree_pct"], 0.0)
    built_pct = _get_col(out, ["core_built_pct", "built_pct"], 0.0)
    crop_pct = _get_col(out, ["core_crop_pct", "crop_pct"], 0.0)
    grass_pct = _get_col(out, ["core_grass_bare_pct", "grass_idle_pct"], 0.0)
    water_pct = _get_col(out, ["core_water_pct", "water_pct"], 0.0)
    surr_built = _get_col(out, ["surrounding_built_500m_pct", "surrounding_built_pct"], 10.0)
    ndmi = _get_col(out, ["ndmi_mean", "ndmi_proxy"], 0.05)
    slope = _get_col(out, ["slope_deg"], 1.0)
    uhi = _get_col(out, ["uhi_intensity_c"], 1.0)

    # 1. Hard Physical Exclusion Mask:
    #    - Never plant on open water (water >= 35%)
    #    - Never replace intact existing forest canopy (tree >= 60%)
    #    - Never recommend steep unstable terrain (slope > 20 deg)
    #    - Never hallucinate planting on 92%+ solid impervious roofs/highways
    excluded = (water_pct >= 35.0) | (tree_pct >= 60.0) | (slope > 20.0) | (built_pct >= 92.0)

    # 2. Physically Plantable Land Fraction (directly from 10m ESA WorldCover):
    #    - Open unpaved grass/shrub/bare soil: 85% physically plantable
    #    - Peri-urban cropland (only where surrounding urban pressure >= 10%): 25% agroforestry buffer
    #    - Built-up urban fabric (<85% built): 8% street-tree / roadside / setback planting
    crop_eligible = np.where((surr_built >= 10.0) | (built_pct >= 5.0), crop_pct, crop_pct * 0.20)
    raw_plant_frac = (0.85 * grass_pct + 0.25 * crop_eligible + 0.08 * np.where(built_pct < 85.0, built_pct, 0.0)) / 100.0
    plant_frac = np.where(excluded, 0.0, np.clip(raw_plant_frac, 0.0, max_feasible_frac))

    plantable_ha = np.round(plant_frac * cell_area_ha, 2)
    plantable_rai = np.round(plantable_ha * 6.25, 1)  # 1 ha = 6.25 Thai rai

    # 3. Ecological Sapling Survival & Growth Suitability Multiplier s_i in [0.45, 1.0]
    ndmi_norm = np.clip((ndmi + 0.15) / 0.45, 0.0, 1.0)
    imperv_pen = np.clip(built_pct / 100.0, 0.0, 1.0)
    slope_pen = np.clip(slope / 25.0, 0.0, 1.0)
    survival_mult = np.clip(0.52 + 0.32 * ndmi_norm + 0.12 * (1.0 - imperv_pen) + 0.04 * (1.0 - slope_pen), 0.45, 1.0)

    # 4. Plantability Score (0 - 100)
    min_ha = 0.5 if scale == "500m" else 10.0
    area_score = np.clip(plant_frac / (0.40 if scale == "500m" else 0.12), 0.0, 1.0)
    plantability_score = np.where(
        excluded | (plantable_ha < min_ha),
        0.0,
        np.round(100.0 * (0.55 * area_score + 0.30 * survival_mult + 0.15 * np.clip(1.0 - water_pct / 40.0, 0.0, 1.0)), 1),
    )

    # 5. Automated Prescriptive Planting Typology
    typologies: List[str] = []
    c_low = np.zeros(len(out), dtype=np.float64)
    c_mean = np.zeros(len(out), dtype=np.float64)
    c_high = np.zeros(len(out), dtype=np.float64)

    for i in range(len(out)):
        if excluded[i] or plantable_ha[i] < min_ha:
            typ = "Not Recommended (Unplantable / Protect Existing)"
        elif grass_pct[i] >= 30.0 and built_pct[i] < 35.0:
            typ = "Urban Woodland / Pocket Forest"
        elif grass_pct[i] >= 12.0 or (built_pct[i] >= 15.0 and grass_pct[i] + 0.3 * crop_pct[i] >= 12.0):
            typ = "15-Min Community Pocket Park"
        elif crop_pct[i] >= 25.0 and (surr_built[i] >= 8.0 or uhi[i] >= 0.8):
            typ = "Peri-Urban Agroforestry Belt"
        elif built_pct[i] >= 35.0 and built_pct[i] < 92.0 and plantable_ha[i] >= min_ha:
            typ = "Urban Street-Tree Corridor"
        else:
            typ = "15-Min Community Pocket Park"

        typologies.append(typ)
        r_lo, r_mid, r_hi = CARBON_RATE_TCO2_HA_YR[typ]
        # Apply survival multiplier & 15% urban pruning/mortality buffer (0.85) per TGO urban guidelines
        eff_ha = plantable_ha[i] * survival_mult[i] * 0.85
        c_low[i] = eff_ha * r_lo
        c_mean[i] = eff_ha * r_mid
        c_high[i] = eff_ha * r_hi

    out["is_physically_plantable"] = (~excluded) & (plantable_ha >= min_ha)
    out["plantable_area_ha"] = plantable_ha
    out["plantable_area_rai"] = plantable_rai
    out["ecological_survival_mult"] = np.round(survival_mult, 3)
    out["plantability_score"] = plantability_score
    out["planting_typology"] = typologies
    out["planting_typology_th"] = [TYPOLOGY_TH[t] for t in typologies]

    # Carbon Co-Benefit (tCO2e / yr and 20-year cumulative)
    out["carbon_seq_tco2_yr"] = np.round(c_mean, 1)
    out["carbon_seq_low_tco2_yr"] = np.round(c_low, 1)
    out["carbon_seq_high_tco2_yr"] = np.round(c_high, 1)
    out["carbon_seq_20yr_tco2"] = np.round(c_mean * 20.0, 0)
    # Approximate tree capacity (~400 trees/ha for pocket forest, ~220 trees/ha for park, ~120 trees/ha for agro/street)
    trees_per_ha = np.array(
        [
            400.0 if t == "Urban Woodland / Pocket Forest"
            else (220.0 if t == "15-Min Community Pocket Park"
                  else (140.0 if t == "Peri-Urban Agroforestry Belt"
                        else (100.0 if t == "Urban Street-Tree Corridor" else 0.0)))
            for t in typologies
        ],
        dtype=np.float64,
    )
    out["est_trees_capacity"] = np.round(plantable_ha * trees_per_ha).astype(int)
    return out


def build_cooling_spillover_kernel(
    df: pd.DataFrame, scale: str = "500m"
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    """Build sparse radial exponential-decay cooling spillover matrix (Doick et al., 2014 / InVEST).

    For each plantable cell i, computes the cooling plume ΔT_{i->j} (°C) reaching every
    neighboring cell j within radius 3 * L_i:
        ΔT_{i->j} = ΔT_{0,i} * eta_plant_i * exp(-d_{ij} / L_i)

    Returns
    -------
    nbr_indices : list of int arrays (neighbor indices j for each cell i)
    nbr_deltas  : list of float arrays (cooling ΔT_{i->j} in °C at each neighbor j)
    pop_uhi_weight : float array (Pop_j * max(UHI_j, 0.25) for each target cell j)
    standalone_spillover : float array (total wide-area Person-°C if cell i alone is planted)
    """
    n = len(df)
    lats = df["lat"].to_numpy(dtype=np.float64)
    lons = df["lon"].to_numpy(dtype=np.float64)
    lat_rad = np.deg2rad(float(np.mean(lats)))
    # Local tangent-plane metric coordinates (meters)
    x_m = lons * 111_320.0 * np.cos(lat_rad)
    y_m = lats * 110_574.0
    coords_m = np.column_stack([x_m, y_m])

    # Local cooling potential ΔT_{0,i} (°C positive magnitude)
    delta_col = "sim_delta_lst_urban_park_c" if "sim_delta_lst_urban_park_c" in df.columns else "sim_delta_lst_park_c"
    dt0 = np.abs(_get_col(df, [delta_col], 0.5))
    # Enforce realistic physical floor for plantable bare/grass/urban cells that have high LST
    uhi = _get_col(df, ["uhi_intensity_c"], 1.0)
    plant_ha = df["plantable_area_ha"].to_numpy(dtype=np.float64)
    plantable = df["is_physically_plantable"].to_numpy(dtype=bool)

    if scale == "500m":
        # 500m city scale: reference full pocket park = 6 ha -> eta in [0.20, 1.0]
        # Decay length L_i in [350 m, 900 m] scaling with sqrt(plantable_ha) (Bowler 2010 / Doick 2014)
        eta = np.clip(np.sqrt(plant_ha / 6.0), 0.20, 1.0)
        decay_L = np.clip(350.0 + 180.0 * np.sqrt(plant_ha), 350.0, 900.0)
        max_radius = 2200.0
    else:
        # 5km national scale: reference green corridor = 120 ha -> eta in [0.20, 1.0]
        # Regional cooling spillover L_i in [3,500 m, 8,500 m]
        eta = np.clip(np.sqrt(plant_ha / 120.0), 0.20, 1.0)
        decay_L = np.clip(3500.0 + 300.0 * np.sqrt(plant_ha), 3500.0, 8500.0)
        max_radius = 18_000.0
    pop = get_non_overlapping_cell_pop(df, scale=scale)
    df["cell_pop_non_overlapping_est"] = np.round(pop, 1)

    # Local cooling realization (at least 0.35°C for genuinely hot plantable cells if tree model under-extrapolated)
    eff_dt0 = np.where(plantable, np.maximum(dt0, np.clip(0.25 * np.maximum(uhi, 0.0), 0.0, 1.2)) * eta, 0.0)

    # Target neighborhood heat-exposure weight: Pop_j * max(UHI_j, 0.25)
    pop_uhi_w = pop * np.clip(uhi, 0.25, 10.0)

    tree = cKDTree(coords_m)
    raw_nbrs = tree.query_ball_point(coords_m, r=max_radius)

    nbr_indices: List[np.ndarray] = []
    nbr_deltas: List[np.ndarray] = []
    standalone_spillover = np.zeros(n, dtype=np.float64)
    beneficiary_pop = np.zeros(n, dtype=np.float64)

    for i in range(n):
        if not plantable[i] or eff_dt0[i] <= 1e-6:
            nbr_indices.append(np.empty(0, dtype=np.int32))
            nbr_deltas.append(np.empty(0, dtype=np.float64))
            continue

        nb = np.asarray(raw_nbrs[i], dtype=np.int32)
        d = np.hypot(x_m[nb] - x_m[i], y_m[nb] - y_m[i])
        cutoff = 3.0 * decay_L[i]
        keep = d <= cutoff
        nb = nb[keep]
        d = d[keep]
        dt_ij = eff_dt0[i] * np.exp(-d / decay_L[i])
        # Keep meaningful cooling (>= 0.05 °C)
        sig = dt_ij >= 0.05
        nb = nb[sig]
        dt_ij = dt_ij[sig]

        nbr_indices.append(nb)
        nbr_deltas.append(dt_ij)
        standalone_spillover[i] = float(np.sum(dt_ij * pop_uhi_w[nb]))
        beneficiary_pop[i] = float(np.sum(pop[nb]))

    df["effective_local_cooling_c"] = np.round(eff_dt0, 2)
    df["cooling_decay_length_m"] = np.round(np.where(plantable, decay_L, 0.0), 0)
    df["spillover_beneficiary_pop"] = np.round(beneficiary_pop).astype(int)
    df["standalone_spillover_impact"] = np.round(standalone_spillover, 1)

    return nbr_indices, nbr_deltas, pop_uhi_w, standalone_spillover


def evaluate_planting_portfolio(
    selected_idx: List[int],
    nbr_indices: List[np.ndarray],
    nbr_deltas: List[np.ndarray],
    pop_uhi_w: np.ndarray,
    carbon_arr: np.ndarray,
    pop_arr: np.ndarray,
    plantable_arr: np.ndarray,
    max_cool_cap_c: float = 4.0,
) -> Dict[str, Any]:
    """Evaluate exact wide-area diminishing-returns cooling network + carbon co-benefit of site set S."""
    n = len(pop_uhi_w)
    # Coverage survival probability prod_{i in S} (1 - dt_{ij} / max_cool_cap_c)
    residual_heat_frac = np.ones(n, dtype=np.float64)
    total_carbon = 0.0
    valid_planted = 0

    for idx in selected_idx:
        if not plantable_arr[idx]:
            continue
        valid_planted += 1
        total_carbon += float(carbon_arr[idx])
        nb = nbr_indices[idx]
        if nb.size > 0:
            p_ij = np.clip(nbr_deltas[idx] / max_cool_cap_c, 0.0, 0.95)
            residual_heat_frac[nb] *= (1.0 - p_ij)

    net_cooling_c = max_cool_cap_c * (1.0 - residual_heat_frac)
    cooled_mask = net_cooling_c >= 0.10
    total_person_degc_uhi = float(np.sum(net_cooling_c * pop_uhi_w))
    total_person_degc = float(np.sum(net_cooling_c * pop_arr))
    total_cooled_pop = int(np.sum(pop_arr[cooled_mask]))
    total_cooled_cells = int(np.sum(cooled_mask))

    return {
        "n_requested": len(selected_idx),
        "n_actually_plantable": valid_planted,
        "plantable_compliance_pct": round(100.0 * valid_planted / max(len(selected_idx), 1), 1),
        "network_cooling_impact_uhi_weighted": round(total_person_degc_uhi, 1),
        "network_person_degc": round(total_person_degc, 1),
        "total_cooled_residents": total_cooled_pop,
        "total_cooled_cells": total_cooled_cells,
        "total_carbon_tco2_yr": round(total_carbon, 1),
        "total_carbon_20yr_tco2": round(total_carbon * 20.0, 0),
        "net_cooling_map_c": net_cooling_c,
    }


def optimize_planting_network(
    df: pd.DataFrame,
    k_sites: int = 20,
    carbon_weight: float = 0.35,
    scale: str = "500m",
    run_benchmarks: bool = True,
) -> Tuple[pd.DataFrame, List[int], Dict[str, Any]]:
    """Run Submodular Lazy-Greedy Spatial Optimization (Nemhauser et al., 1978; Minoux, 1978).

    Selects K physically plantable sites that jointly maximize:
      F(S) = (1 - lambda_C) * Normalized_WideArea_Cooling_Network(S) + lambda_C * Normalized_Carbon(S)
    automatically penalizing spatial overlap between nearby cooling plumes.

    Returns
    -------
    enriched_df : DataFrame with plantability, carbon, spillover, optimal rank, and network cooling plume.
    selected_indices : list of int row indices in optimal marginal-gain selection order.
    summary : dict with portfolio KPIs, Pareto-ready totals, and 5-baseline comparison.
    """
    enriched = compute_plantability_and_carbon(df, scale=scale)
    nbr_indices, nbr_deltas, pop_uhi_w, standalone_spill = build_cooling_spillover_kernel(enriched, scale=scale)

    n = len(enriched)
    plantable = enriched["is_physically_plantable"].to_numpy(dtype=bool)
    carbon = enriched["carbon_seq_tco2_yr"].to_numpy(dtype=np.float64)
    pop_arr = get_non_overlapping_cell_pop(enriched, scale=scale)
    max_cool_cap = 4.0

    cand_indices = np.where(plantable)[0]
    k_eff = min(int(k_sites), len(cand_indices))

    # Normalization scales (robust 95th percentile of single-site gains so cooling & carbon share [0,1] scale)
    cool_scale = float(np.percentile(standalone_spill[cand_indices], 95)) if len(cand_indices) > 0 else 1.0
    carb_scale = float(np.percentile(carbon[cand_indices], 95)) if len(cand_indices) > 0 else 1.0
    cool_scale = max(cool_scale, 1e-6)
    carb_scale = max(carb_scale, 1e-6)

    lam_c = float(np.clip(carbon_weight, 0.0, 1.0))
    lam_cool = 1.0 - lam_c

    # Accelerated Lazy-Greedy (CELF / Minoux 1978) for exact monotone submodular maximization
    residual_heat = np.ones(n, dtype=np.float64)
    selected: List[int] = []
    marginal_cool_gains: Dict[int, float] = {}
    marginal_obj_gains: Dict[int, float] = {}

    def _marginal_gain(idx: int) -> Tuple[float, float]:
        nb = nbr_indices[idx]
        if nb.size > 0:
            p_ij = np.clip(nbr_deltas[idx] / max_cool_cap, 0.0, 0.95)
            delta_cool_impact = float(np.sum((max_cool_cap * residual_heat[nb] * p_ij) * pop_uhi_w[nb]))
        else:
            delta_cool_impact = 0.0
        obj = lam_cool * (delta_cool_impact / cool_scale) + lam_c * (carbon[idx] / carb_scale)
        return obj, delta_cool_impact

    # Initialize max-heap with (-upper_bound_gain, iteration_checked, idx)
    heap: List[Tuple[float, int, int]] = []
    for idx in cand_indices:
        g0, _ = _marginal_gain(int(idx))
        heapq.heappush(heap, (-g0, 0, int(idx)))

    for step in range(1, k_eff + 1):
        while heap:
            neg_ub, last_step, idx = heapq.heappop(heap)
            if last_step == step:
                # Top element is guaranteed exact maximum by submodularity!
                selected.append(idx)
                obj_g, cool_g = _marginal_gain(idx)
                marginal_obj_gains[idx] = obj_g
                marginal_cool_gains[idx] = cool_g
                nb = nbr_indices[idx]
                if nb.size > 0:
                    p_ij = np.clip(nbr_deltas[idx] / max_cool_cap, 0.0, 0.95)
                    residual_heat[nb] *= (1.0 - p_ij)
                break
            else:
                fresh_g, _ = _marginal_gain(idx)
                heapq.heappush(heap, (-fresh_g, step, idx))

    # Annotate optimal network selection & resulting wide-area cooling plume onto enriched DataFrame
    opt_rank = np.zeros(n, dtype=int)
    marg_cool_arr = np.zeros(n, dtype=np.float64)
    for rank_i, idx in enumerate(selected, start=1):
        opt_rank[idx] = rank_i
        marg_cool_arr[idx] = marginal_cool_gains.get(idx, 0.0)

    opt_eval = evaluate_planting_portfolio(selected, nbr_indices, nbr_deltas, pop_uhi_w, carbon, pop_arr, plantable, max_cool_cap)

    enriched["optimal_plant_rank"] = opt_rank
    enriched["is_optimal_planting_site"] = opt_rank > 0
    enriched["marginal_spillover_gain"] = np.round(marg_cool_arr, 1)
    enriched["network_cooling_plume_c"] = np.round(opt_eval["net_cooling_map_c"], 2)

    # Combined single-site prescription score (0-100) for intuitive map exploration
    raw_presc = np.where(
        plantable,
        lam_cool * (standalone_spill / cool_scale) + lam_c * (carbon / carb_scale),
        0.0,
    )
    p99 = float(np.percentile(raw_presc[cand_indices], 99)) if len(cand_indices) > 0 else 1.0
    enriched["prescriptive_planting_score"] = np.round(np.clip(100.0 * raw_presc / max(p99, 1e-6), 0.0, 100.0), 1)

    # Benchmark against 4 conventional baselines on exact same K budget
    benchmark_rows: List[Dict[str, Any]] = []
    if run_benchmarks and k_eff > 0:
        strategies: List[Tuple[str, List[int]]] = [
            ("Module E: Submodular Spatial Optimizer (Proposed)", selected),
            (
                "Naive Top-K Independent (No Overlap Penalty)",
                enriched.loc[plantable].sort_values("prescriptive_planting_score", ascending=False).index[:k_eff].tolist(),
            ),
            (
                "Highest-LST First (No Plantability Check)",
                enriched.sort_values("lst_mean_c", ascending=False).index[:k_eff].tolist(),
            ),
            (
                "Lowest-NDVI First (No Plantability Check)",
                enriched.sort_values("ndvi_mean", ascending=True).index[:k_eff].tolist(),
            ),
        ]

        for s_name, s_idx in strategies:
            ev = evaluate_planting_portfolio(s_idx, nbr_indices, nbr_deltas, pop_uhi_w, carbon, pop_arr, plantable, max_cool_cap)
            ev_clean = {k: v for k, v in ev.items() if k != "net_cooling_map_c"}
            benchmark_rows.append({"Strategy": s_name, **ev_clean})

        # 30-seed Random Plantable Baseline
        rng = np.random.default_rng(42)
        rand_evals = [
            evaluate_planting_portfolio(
                rng.choice(cand_indices, size=k_eff, replace=False).tolist(),
                nbr_indices, nbr_deltas, pop_uhi_w, carbon, pop_arr, plantable, max_cool_cap,
            )
            for _ in range(30)
        ]
        benchmark_rows.append(
            {
                "Strategy": "Random Plantable Sites (30-seed mean)",
                "n_requested": k_eff,
                "n_actually_plantable": k_eff,
                "plantable_compliance_pct": 100.0,
                "network_cooling_impact_uhi_weighted": round(float(np.mean([e["network_cooling_impact_uhi_weighted"] for e in rand_evals])), 1),
                "network_person_degc": round(float(np.mean([e["network_person_degc"] for e in rand_evals])), 1),
                "total_cooled_residents": int(np.mean([e["total_cooled_residents"] for e in rand_evals])),
                "total_cooled_cells": int(np.mean([e["total_cooled_cells"] for e in rand_evals])),
                "total_carbon_tco2_yr": round(float(np.mean([e["total_carbon_tco2_yr"] for e in rand_evals])), 1),
                "total_carbon_20yr_tco2": round(float(np.mean([e["total_carbon_20yr_tco2"] for e in rand_evals])), 0),
            }
        )

    opt_clean = {k: v for k, v in opt_eval.items() if k != "net_cooling_map_c"}
    summary: Dict[str, Any] = {
        "scale": scale,
        "k_sites": k_eff,
        "carbon_weight_lambda": lam_c,
        "total_cells": n,
        "physically_plantable_cells": int(plantable.sum()),
        "plantable_share_pct": round(100.0 * float(plantable.mean()), 1),
        "total_plantable_area_ha": round(float(enriched.loc[selected, "plantable_area_ha"].sum()), 1),
        "total_est_trees": int(enriched.loc[selected, "est_trees_capacity"].sum()),
        "optimal_portfolio": opt_clean,
        "benchmark_comparison": benchmark_rows,
    }
    if len(benchmark_rows) >= 5:
        opt_cool = benchmark_rows[0]["network_cooling_impact_uhi_weighted"]
        naive_cool = benchmark_rows[1]["network_cooling_impact_uhi_weighted"]
        lst_cool = benchmark_rows[2]["network_cooling_impact_uhi_weighted"]
        rand_cool = benchmark_rows[4]["network_cooling_impact_uhi_weighted"]
        opt_carb = benchmark_rows[0]["total_carbon_tco2_yr"]
        rand_carb = benchmark_rows[4]["total_carbon_tco2_yr"]
        summary["gains_pct"] = {
            "cooling_vs_random_pct": round((opt_cool / max(rand_cool, 1e-6) - 1.0) * 100.0, 1),
            "cooling_vs_highest_lst_pct": round((opt_cool / max(lst_cool, 1e-6) - 1.0) * 100.0, 1),
            "cooling_vs_naive_topk_pct": round((opt_cool / max(naive_cool, 1e-6) - 1.0) * 100.0, 1),
            "carbon_vs_random_pct": round((opt_carb / max(rand_carb, 1e-6) - 1.0) * 100.0, 1),
        }

    return enriched, selected, summary
