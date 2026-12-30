"""Module D — Environmental Investment Prioritization & Baseline Benchmarking.

Transparent multi-criteria decision framework for prioritizing urban parcels for heat-mitigation
investment, explicitly accounting for:
- Existing thermal stress & environmental deficit (100 - GEEI).
- Simulated cooling potential (ΔLST °C) penalized by prediction uncertainty.
- Local population heat exposure within 500m.
- Ownership & regulatory feasibility constraints (NEVER assumes private land is freely available).
- Estimated implementation cost efficiency (cooling per million THB).

Formally benchmarks the proposed framework against 5 baselines:
1. Largest Parcel First
2. Highest LST First
3. Lowest NDVI First
4. Population Exposure First
5. Random Prioritization (100-seed Monte Carlo average)
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi - lo < 1e-9:
        return np.full_like(arr, 0.5, dtype=float)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def compute_investment_prioritization(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute Environmental Investment Priority Score (0-100) and benchmark against 5 baselines."""
    out = df.copy()

    # Ownership & regulatory feasibility factor (transparently modeled without fabricating title deeds):
    # - Public/institutional anchor or canal/fringe conservation zone -> higher public-partnership feasibility
    # - High-value private commercial fringe (e.g., Bang Na high price/sqw) -> lower acquisition feasibility
    #   (requires voluntary CSR / BMA 15-minute park lease / tax-incentive partnership rather than expropriation)
    price = out["est_price_per_sqw_thb"].astype(float)
    feasibility = np.where(
        out["is_anchor"].astype(bool),
        0.85,
        np.where(
            out["land_cover_group"].isin(["underutilized_bare", "underutilized_shrub_grass"]),
            np.clip(0.80 - 0.35 * (price / 120_000.0), 0.35, 0.78),
            np.where(
                out["land_cover_group"] == "cropland_periurban",
                0.45,  # Agricultural conservation / active farmer constraint
                0.20,  # Already built-up or already dense canopy
            ),
        ),
    )
    out["ownership_feasibility_factor"] = np.round(feasibility, 2)
    out["ownership_constraint_note"] = np.where(
        out["is_anchor"].astype(bool),
        "Public/Reference Site (Verify BMA/Agency Jurisdiction)",
        np.where(
            price >= 80_000.0,
            "High-Value Private Urban Fringe (Voluntary CSR / Lease Partnership Required — Not Publicly Available)",
            "Peri-Urban Private/Mixed Tenure (Requires Land Dept. Verification & Owner Consent)",
        ),
    )

    # Conservative cooling gain (penalized by 0.5 * uncertainty so noisy predictions do not dominate)
    raw_cool = np.maximum(0.0, -out["sim_delta_lst_urban_park_c"].astype(float).to_numpy())
    unc_c = out["sim_cooling_uncertainty_c"].astype(float).to_numpy()
    conservative_cool = np.maximum(0.0, raw_cool - 0.35 * unc_c)

    cost_m_thb = np.maximum(0.25, out["cost_park_mid_thb"].astype(float).to_numpy() / 1_000_000.0)
    pop_500m = out["pop_within_500m"].astype(float).to_numpy()
    env_deficit = np.maximum(0.0, 100.0 - out["geei_score"].astype(float).to_numpy())

    # Risk-adjusted population-weighted cooling per million THB
    cost_eff_person_c_per_m = (conservative_cool * pop_500m) / cost_m_thb

    # Candidate mask (exclude water, dense tree canopy, and >65% built-up)
    eligible = (
        out["is_candidate_underutilized"].astype(bool)
        & (out["land_cover_group"] != "water_wetland")
        & (out["land_cover_group"] != "tree_canopy")
    ).to_numpy()

    # Composite Environmental Investment Priority Score (0-100)
    c_cool = _norm01(conservative_cool)
    c_pop = _norm01(pop_500m)
    c_def = _norm01(env_deficit)
    c_eff = _norm01(np.log1p(cost_eff_person_c_per_m))
    c_unc_pen = 1.0 - _norm01(out["behavioral_uncertainty"].astype(float).to_numpy())

    priority_raw = (
        0.28 * c_cool
        + 0.24 * c_pop
        + 0.16 * c_def
        + 0.18 * c_eff
        + 0.08 * feasibility
        + 0.06 * c_unc_pen
    ) * 100.0

    out["cooling_per_million_thb_person_c"] = np.round(cost_eff_person_c_per_m, 1)
    out["investment_priority_score"] = np.round(np.where(eligible, priority_raw, priority_raw * 0.15), 1)
    out["priority_tier"] = np.where(
        ~eligible,
        "Non-Target (Water / Built / Existing Canopy)",
        np.where(
            out["investment_priority_score"] >= 65.0,
            "Tier 1: High-Priority Restoration Opportunity",
            np.where(
                out["investment_priority_score"] >= 45.0,
                "Tier 2: Moderate Opportunity (Feasibility Review)",
                "Tier 3: Lower Priority / Monitor",
            ),
        ),
    )

    # Benchmark proposed framework against 5 baselines across eligible candidate parcels
    cand = out[eligible].copy().reset_index(drop=True)
    bench_rows: List[Dict[str, Any]] = []

    if len(cand) >= 10:
        for top_pct in (0.20, 0.30):
            k = max(3, int(round(len(cand) * top_pct)))
            strategies = {
                "ILM 6.0 Opportunity Prioritization (Proposed)": cand.sort_values("investment_priority_score", ascending=False).head(k),
                "Baseline 1: Largest Parcel First": cand.sort_values("est_parcel_area_rai", ascending=False).head(k),
                "Baseline 2: Highest LST First": cand.sort_values("lst_mean_c", ascending=False).head(k),
                "Baseline 3: Lowest NDVI First": cand.sort_values("ndvi_mean", ascending=True).head(k),
                "Baseline 4: Population Exposure First": cand.sort_values("pop_within_500m", ascending=False).head(k),
            }

            for s_name, sel in strategies.items():
                total_cost_m = float(sel["cost_park_mid_thb"].sum() / 1_000_000.0)
                total_person_c = float(sel["cooling_benefit_person_c"].sum())
                mean_cool_c = float(np.maximum(0.0, -sel["sim_delta_lst_urban_park_c"]).mean())
                mean_feas = float(sel["ownership_feasibility_factor"].mean())
                mean_unc = float(sel["behavioral_uncertainty"].mean())
                bench_rows.append(
                    {
                        "Budget_Tier": f"Top {int(top_pct * 100)}% (n={k})",
                        "Strategy": s_name,
                        "Total_Person_DegC": round(total_person_c, 0),
                        "Person_DegC_per_MTHB": round(total_person_c / max(0.1, total_cost_m), 1),
                        "Mean_Cooling_C": round(mean_cool_c, 2),
                        "Total_Est_Cost_MTHB": round(total_cost_m, 2),
                        "Mean_Feasibility": round(mean_feas, 2),
                        "Mean_Uncertainty": round(mean_unc, 3),
                    }
                )

            # Baseline 5: Random prioritization (100 seeds)
            rng = np.random.default_rng(2027)
            rand_pc, rand_eff, rand_cool, rand_cost, rand_feas, rand_unc = [], [], [], [], [], []
            for _ in range(100):
                sel = cand.iloc[rng.choice(len(cand), size=k, replace=False)]
                tc = float(sel["cost_park_mid_thb"].sum() / 1_000_000.0)
                tp = float(sel["cooling_benefit_person_c"].sum())
                rand_pc.append(tp)
                rand_eff.append(tp / max(0.1, tc))
                rand_cool.append(float(np.maximum(0.0, -sel["sim_delta_lst_urban_park_c"]).mean()))
                rand_cost.append(tc)
                rand_feas.append(float(sel["ownership_feasibility_factor"].mean()))
                rand_unc.append(float(sel["behavioral_uncertainty"].mean()))

            bench_rows.append(
                {
                    "Budget_Tier": f"Top {int(top_pct * 100)}% (n={k})",
                    "Strategy": "Baseline 5: Random (100-seed Mean)",
                    "Total_Person_DegC": round(float(np.mean(rand_pc)), 0),
                    "Person_DegC_per_MTHB": round(float(np.mean(rand_eff)), 1),
                    "Mean_Cooling_C": round(float(np.mean(rand_cool)), 2),
                    "Total_Est_Cost_MTHB": round(float(np.mean(rand_cost)), 2),
                    "Mean_Feasibility": round(float(np.mean(rand_feas)), 2),
                    "Mean_Uncertainty": round(float(np.mean(rand_unc)), 3),
                }
            )

    bench_df = pd.DataFrame(bench_rows)

    # Compute exact lift vs Random and vs Highest LST at Top 20%
    summary: Dict[str, Any] = {"n_eligible_candidates": int(len(cand))}
    if not bench_df.empty:
        t20 = bench_df[bench_df["Budget_Tier"].str.startswith("Top 20%")]
        prop = t20[t20["Strategy"].str.startswith("ILM 6.0")].iloc[0]
        rand = t20[t20["Strategy"].str.startswith("Baseline 5")].iloc[0]
        lst_b = t20[t20["Strategy"].str.startswith("Baseline 2")].iloc[0]
        summary.update(
            {
                "top20_proposed_person_degC_per_mthb": float(prop["Person_DegC_per_MTHB"]),
                "top20_random_person_degC_per_mthb": float(rand["Person_DegC_per_MTHB"]),
                "top20_highest_lst_person_degC_per_mthb": float(lst_b["Person_DegC_per_MTHB"]),
                "efficiency_gain_vs_random_pct": round(
                    ((float(prop["Person_DegC_per_MTHB"]) - float(rand["Person_DegC_per_MTHB"])) / max(1.0, float(rand["Person_DegC_per_MTHB"]))) * 100.0,
                    1,
                ),
                "efficiency_gain_vs_highest_lst_pct": round(
                    ((float(prop["Person_DegC_per_MTHB"]) - float(lst_b["Person_DegC_per_MTHB"])) / max(1.0, float(lst_b["Person_DegC_per_MTHB"]))) * 100.0,
                    1,
                ),
            }
        )

    return out, bench_df, summary
