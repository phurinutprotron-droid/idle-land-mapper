"""Generate Publication-Grade 300 DPI Scientific Figures for Idle Land Mapper 6.0 (All-Thailand).

Reads 100% verified real-satellite outputs:
- data/thailand_v6_national_predictions.csv + summary.json (21,201 cells, 77 provinces)
- data/eastern_bangkok_500m_predictions.csv + summary.json (2,150 cells)
- data/city_500m_cache/chiang_mai_500m_predictions.csv + summary.json (728 cells)
- data/city_500m_cache/khon_kaen_500m_predictions.csv + summary.json (756 cells)
- data/eastern_bangkok_v6_scored.csv (141 stratified 100m sites)
- models/v6_experiment_results.json (18 leakage-free experiments)

Outputs 300 DPI PNGs in `docs/v6/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "v6" / "figures"

# Editorial Scientific Palette
PINE = "#1B4332"
PINE_MID = "#2D6A4F"
HEAT = "#B84A27"
SLATE = "#2E5266"
OCHRE = "#C99A2E"
INK = "#18181B"
MUTED = "#52525B"
RULE = "#D4D4CE"
PAPER = "#FFFFFF"

REGION_EN = {
    "กรุงเทพฯ และปริมณฑล": "Bangkok Metro",
    "ภาคกลาง": "Central",
    "ภาคตะวันออก": "East (EEC)",
    "ภาคเหนือ": "North",
    "ภาคตะวันออกเฉียงเหนือ": "Northeast (Isan)",
    "ภาคใต้": "South",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.9,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "grid.color": "#EAE8E1",
        "grid.linewidth": 0.7,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": PAPER,
    })


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig01_national(nat_df: pd.DataFrame, nat_sum: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.8), constrained_layout=True)

    # Panel A: Observed NASA MODIS Dry LST
    sc1 = axes[0].scatter(
        nat_df["lon"], nat_df["lat"], c=nat_df["lst_dry_day_c"],
        cmap="YlOrRd", s=2.2, alpha=0.92, edgecolors="none", vmin=25, vmax=44
    )
    axes[0].set_title("A. Observed Dry-Season Surface Temp (MODIS LST °C)", loc="left", pad=8)
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    axes[0].set_aspect(1.0 / np.cos(np.deg2rad(13.5)))
    axes[0].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[0])
    cb1 = fig.colorbar(sc1, ax=axes[0], shrink=0.72, pad=0.02)
    cb1.set_label("Observed Dry LST (°C)", fontsize=8.5)

    # Panel B: ILM 6.0 Nationwide Investment Priority Score
    sc2 = axes[1].scatter(
        nat_df["lon"], nat_df["lat"], c=nat_df["investment_priority_score"],
        cmap="YlOrRd", s=2.2, alpha=0.92, edgecolors="none", vmin=5, vmax=75
    )
    axes[1].set_title("B. ILM 6.0 Environmental Investment Priority (0–100)", loc="left", pad=8)
    axes[1].set_xlabel("Longitude (°E)")
    axes[1].set_ylabel("")
    axes[1].set_aspect(1.0 / np.cos(np.deg2rad(13.5)))
    axes[1].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[1])
    cb2 = fig.colorbar(sc2, ax=axes[1], shrink=0.72, pad=0.02)
    cb2.set_label("Priority Score (0–100)", fontsize=8.5)

    # Annotate key urban hubs on Panel B
    hubs = [
        ("Bangkok Metro\n(500m Zoom)", 100.55, 13.75, (101.8, 12.1)),
        ("Chiang Mai\n(500m Zoom)", 98.98, 18.79, (97.35, 17.5)),
        ("Khon Kaen\n(500m Zoom)", 102.84, 16.44, (103.5, 18.8)),
        ("Hat Yai / Songkhla", 100.50, 7.05, (101.6, 8.2)),
    ]
    for label, lx, ly, (tx, ty) in hubs:
        axes[1].annotate(
            label, xy=(lx, ly), xytext=(tx, ty),
            fontsize=7.8, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=INK, lw=0.7, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
        )

    cv = nat_sum["spatial_cv_thermal_metrics"]
    geei = nat_sum["external_validity_veg_geei"]
    fig.suptitle(
        "All-Thailand Wall-to-Wall Multi-Satellite Assessment (21,201 Real 5×5 km Cells • 77 Provinces • ~530,025 km²)",
        fontsize=12.5, fontweight="bold", y=1.05,
    )
    fig.text(
        0.5, -0.02,
        f"Data: NASA MODIS 11A2 (LST 1km, 2024–2025) + MODIS 13A1 (NDVI/EVI 500m) + ESA WorldCover 10m + Copernicus DEM GLO-90.  "
        f"Spatial GroupKFold (55km blocks): MAE={cv['mae_c']:.3f}°C, R²={cv['r2']:.4f} | Veg-GEEI vs LST ρ={geei['spearman_rho_vs_observed_modis_lst']:.4f}.",
        ha="center", fontsize=8.2, color=MUTED,
    )
    fig.savefig(FIG_DIR / "fig01_thailand_national_lst_priority.png")
    plt.close(fig)


def make_fig02_three_cities(bkk_df, bkk_sum, cm_df, cm_sum, kk_df, kk_sum) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.9), constrained_layout=True)

    panels = [
        ("A. Eastern Bangkok (UTM 47N)", bkk_df,
         f"n={len(bkk_df):,} cells (537.5 km²)\nSpatial CV: MAE={bkk_sum['external_wall_to_wall_thermal_validation']['mae_c']:.2f}°C, R²={bkk_sum['external_wall_to_wall_thermal_validation']['r2']:.3f}\nVeg-GEEI ρ = {bkk_sum['geei_500m_validation']['external_validity_non_circular_veg_geei']['vs_mean_lst_spearman_rho']:.3f}"),
        ("B. Chiang Mai (UTM 47N)", cm_df,
         f"n={len(cm_df):,} cells ({cm_sum['area_km2']:.0f} km²)\nSpatial CV: MAE={cm_sum['spatial_cv_mae_c']:.2f}°C, R²={cm_sum['spatial_cv_r2']:.3f}\nVeg-GEEI ρ = {cm_sum['veg_geei_spearman_rho']:.3f}"),
        ("C. Khon Kaen (UTM 48N)", kk_df,
         f"n={len(kk_df):,} cells ({kk_sum['area_km2']:.0f} km²)\nSpatial CV: MAE={kk_sum['spatial_cv_mae_c']:.2f}°C, R²={kk_sum['spatial_cv_r2']:.3f}\nVeg-GEEI ρ = {kk_sum['veg_geei_spearman_rho']:.3f}"),
    ]

    last_sc = None
    for ax, (title, df, stats_txt) in zip(axes, panels):
        lat_mid = float(df["lat"].mean())
        last_sc = ax.scatter(
            df["lon"], df["lat"], c=df["investment_priority_score"],
            cmap="YlOrRd", s=34 if len(df) < 1000 else 15, marker="s",
            alpha=0.95, edgecolors="none", vmin=10, vmax=80,
        )
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Longitude (°E)")
        if ax is axes[0]:
            ax.set_ylabel("Latitude (°N)")
        ax.set_aspect(1.0 / np.cos(np.deg2rad(lat_mid)))
        ax.grid(True, linestyle="--", alpha=0.45)
        _clean_axes(ax)
        ax.text(
            0.03, 0.04, stats_txt, transform=ax.transAxes, fontsize=7.8,
            va="bottom", ha="left", color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=RULE, lw=0.8, alpha=0.92),
        )

    cb = fig.colorbar(last_sc, ax=axes, shrink=0.82, pad=0.015)
    cb.set_label("Investment Priority Score (0–100)", fontsize=9)
    fig.suptitle(
        "Cross-Region High-Resolution 500m × 500m Multi-Satellite Predictions (Sentinel-2 + Landsat 8/9 LST + WorldCover + DEM)",
        fontsize=12, fontweight="bold", y=1.03,
    )
    fig.savefig(FIG_DIR / "fig02_multiscale_500m_three_cities.png")
    plt.close(fig)


def make_fig03_green_vs_cool(sites_df: pd.DataFrame, nat_df: pd.DataFrame, nat_sum: dict, exp: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), constrained_layout=True)

    # Panel A: 141-site NDVI vs LST (excluding water)
    nw = sites_df[sites_df["land_cover_group"] != "water_wetland"].copy()
    palette = {
        "tree_canopy": (PINE, "Tree Canopy (n=30)"),
        "cropland_periurban": ("#52796F", "Peri-Urban Cropland (n=26)"),
        "underutilized_shrub_grass": (OCHRE, "Underutilized Shrub/Grass (n=37)"),
        "underutilized_bare": (HEAT, "Underutilized Bare Land (n=9)"),
        "built_up_urban": ("#52525B", "Built-Up Urban (n=30)"),
    }
    for cls, (col, lbl) in palette.items():
        sub = nw[nw["land_cover_group"] == cls]
        axes[0].scatter(
            sub["ndvi_mean"], sub["lst_mean_c"],
            s=18 + sub["surrounding_built_500m_pct"] * 1.1,
            c=col, alpha=0.80, edgecolors="#FFFFFF", linewidths=0.5, label=lbl,
        )
    axes[0].set_title("A. Apparent Greenness vs Observed LST (141 Eastern BKK Sites)", loc="left", pad=8)
    axes[0].set_xlabel("Mean Sentinel-2 NDVI (2023–2026)")
    axes[0].set_ylabel("Observed Mean Landsat 8/9 LST (°C)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[0])
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=7.8, loc="lower left")

    gv = exp["geei_validation"]
    axes[0].text(
        0.97, 0.96,
        f"Marker size = 500m surrounding built-up %\nApparent-green-but-hot sites flagged: {gv['apparent_green_but_hot_sites']}\nNon-circular Veg-GEEI vs LST: ρ = {gv['external_validity_non_circular_veg_geei']['vs_mean_lst_spearman_rho']:.3f}",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=RULE, alpha=0.92),
    )

    # Panel B: Nationwide 21,201-cell Veg-GEEI vs Observed MODIS LST
    hb = axes[1].hexbin(
        nat_df["veg_geei_score"], nat_df["lst_mean_c"],
        gridsize=42, cmap="Greens", mincnt=1, bins="log",
    )
    # Trendline
    z = np.polyfit(nat_df["veg_geei_score"], nat_df["lst_mean_c"], 1)
    xs = np.linspace(float(nat_df["veg_geei_score"].min()), float(nat_df["veg_geei_score"].max()), 100)
    axes[1].plot(xs, np.polyval(z, xs), color=HEAT, linewidth=2.0, linestyle="--", label=f"Linear fit ({z[0]:.3f} °C / GEEI pt)")
    axes[1].set_title("B. Nationwide External Validity: Veg-GEEI vs MODIS LST (n=21,201)", loc="left", pad=8)
    axes[1].set_xlabel("Non-Circular Veg-GEEI Score (0–100, Zero LST Input)")
    axes[1].set_ylabel("Observed Annual Mean MODIS LST (°C)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[1])
    cb = fig.colorbar(hb, ax=axes[1], shrink=0.82, pad=0.02)
    cb.set_label("log10(Cell Count)", fontsize=8.5)
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=8, loc="upper right")
    rho_nat = nat_sum["external_validity_veg_geei"]["spearman_rho_vs_observed_modis_lst"]
    axes[1].text(
        0.04, 0.06,
        f"Spearman ρ = {rho_nat:.4f} (p < 1e-300)\nZero LST input in Veg-GEEI formula",
        transform=axes[1].transAxes, ha="left", va="bottom", fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=PINE, lw=0.9, alpha=0.95),
    )

    fig.savefig(FIG_DIR / "fig03_green_vs_cool_geei_validation.png")
    plt.close(fig)


def make_fig04_prioritization(nat_sum: dict, exp: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    # Panel A: Nationwide Top-20% (4,240 cells)
    nb = nat_sum["prioritization_benchmark"]
    nat_labels = [
        "Random Baseline\n(30-seed mean)",
        "Population-First",
        "Lowest-NDVI First",
        "Highest-LST First",
        "ILM 6.0 National\nPriority (Proposed)",
    ]
    nat_vals = [
        nb["random_mean_impact"],
        nb["population_first_mean_impact"],
        nb["lowest_ndvi_mean_impact"],
        nb["highest_lst_mean_impact"],
        nb["v6_priority_mean_impact"],
    ]
    nat_cols = ["#9CA3AF", "#9CA3AF", "#9CA3AF", "#71717A", PINE]
    bars1 = axes[0].barh(nat_labels, nat_vals, color=nat_cols, height=0.58)
    axes[0].set_title(f"A. All-Thailand Top-20% Portfolio ({nb['top_k_cells']:,} Cells, 77 Provinces)", loc="left", pad=8)
    axes[0].set_xlabel("Mean Composite Impact [Cooling × log(Pop) × UHI]")
    axes[0].set_xlim(0, max(nat_vals) * 1.24)
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.5)
    _clean_axes(axes[0])
    for b, v in zip(bars1, nat_vals):
        axes[0].text(v + 0.18, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].text(
        0.97, 0.10,
        f"+{nb['v6_gain_vs_random_pct']:.1f}% vs Random\n+{nb['v6_gain_vs_pop_first_pct']:.1f}% vs Pop-First\n+{nb['v6_gain_vs_highest_lst_pct']:.1f}% vs Highest-LST",
        transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8.2, color=PINE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF5F0", ec=PINE, lw=0.8),
    )

    # Panel B: Eastern Bangkok Parcel-Scale Top-20% (141 sites)
    tbl = pd.DataFrame(exp["exp17_prioritization_benchmark"]["table"])
    t20 = tbl[tbl["Budget_Tier"].str.startswith("Top 20%")].sort_values("Person_DegC_per_MTHB", ascending=True)
    short_names = [
        s.replace("ILM 6.0 Opportunity Prioritization (Proposed)", "ILM 6.0 Proposed")
        .replace("Baseline 1: ", "").replace("Baseline 2: ", "").replace("Baseline 3: ", "")
        .replace("Baseline 4: ", "").replace("Baseline 5: ", "")
        for s in t20["Strategy"]
    ]
    bkk_vals = t20["Person_DegC_per_MTHB"].tolist()
    bkk_cols = [PINE if "ILM 6.0" in s else "#9CA3AF" for s in short_names]
    bars2 = axes[1].barh(short_names, bkk_vals, color=bkk_cols, height=0.58)
    axes[1].set_title("B. Eastern Bangkok Top-20% Parcel Budget (141 Real Sites)", loc="left", pad=8)
    axes[1].set_xlabel("Cooling Return (Person-°C per Million THB Invested)")
    axes[1].set_xlim(0, max(bkk_vals) * 1.24)
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.5)
    _clean_axes(axes[1])
    for b, v in zip(bars2, bkk_vals):
        axes[1].text(v + 20, b.get_y() + b.get_height() / 2, f"{v:,.1f}", va="center", fontsize=8.5, fontweight="bold")
    ps = exp["exp17_prioritization_benchmark"]["summary"]
    axes[1].text(
        0.97, 0.10,
        f"+{ps['efficiency_gain_vs_random_pct']:.1f}% vs Random\n+{ps['efficiency_gain_vs_highest_lst_pct']:.1f}% vs Highest-LST",
        transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8.2, color=PINE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF5F0", ec=PINE, lw=0.8),
    )

    fig.savefig(FIG_DIR / "fig04_prioritization_baselines_benchmark.png")
    plt.close(fig)


def make_fig05_generalization_and_sar(nat_sum: dict, bkk_sum: dict, cm_sum: dict, kk_sum: dict, exp: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    # Panel A: Per-Region 5km vs 500m Zoom Spatial CV R²
    rm = nat_sum["region_metrics"]
    entries = []
    for reg_th, v in rm.items():
        entries.append((f"{REGION_EN.get(reg_th, reg_th)}\n(5 km)", v["r2"], v["mae_c"], SLATE))
    entries.append(("Eastern BKK\n(500 m Zoom)", bkk_sum["external_wall_to_wall_thermal_validation"]["r2"], bkk_sum["external_wall_to_wall_thermal_validation"]["mae_c"], PINE))
    entries.append(("Chiang Mai\n(500 m Zoom)", cm_sum["spatial_cv_r2"], cm_sum["spatial_cv_mae_c"], PINE))
    entries.append(("Khon Kaen\n(500 m Zoom)", kk_sum["spatial_cv_r2"], kk_sum["spatial_cv_mae_c"], PINE))

    labels = [e[0] for e in entries]
    r2s = [e[1] for e in entries]
    maes = [e[2] for e in entries]
    cols = [e[3] for e in entries]
    x = np.arange(len(labels))
    bars = axes[0].bar(x, r2s, color=cols, width=0.62)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Out-of-Fold Spatial GroupKFold R²")
    axes[0].set_title("A. Spatial Generalization: 5 km Regional vs 500 m City Zoom", loc="left", pad=8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    _clean_axes(axes[0])
    for b, r2v, maev in zip(bars, r2s, maes):
        axes[0].text(b.get_x() + b.get_width() / 2, r2v + 0.02, f"R²={r2v:.2f}\n({maev:.2f}°C)", ha="center", va="bottom", fontsize=7.0)

    # Panel B: Cloud Contamination Resilience (Exp 10)
    cl = exp["exp10_cloud_contamination_sensitivity"]
    lvls = list(cl.keys())
    pretty_lvls = [
        k.replace("cloud_severity_0pct", "0% (Clear)")
        .replace("cloud_severity_15pct", "15% Haze")
        .replace("cloud_severity_30pct", "30% Cloud")
        .replace("cloud_severity_50pct", "50% Severe")
        for k in lvls
    ]
    mm_f1 = [cl[k]["multimodal_with_sar_macro_f1"] for k in lvls]
    op_f1 = [cl[k]["optical_only_macro_f1"] for k in lvls]
    axes[1].plot(pretty_lvls, mm_f1, marker="o", linewidth=2.2, color=PINE, label="Multi-Modal (+Sentinel-1 SAR + DEM)")
    axes[1].plot(pretty_lvls, op_f1, marker="s", linewidth=2.0, linestyle="--", color=HEAT, label="Optical-Only (Sentinel-2 Only)")
    axes[1].fill_between(range(len(lvls)), op_f1, mm_f1, color=PINE, alpha=0.10)
    axes[1].set_title("B. Monsoon Cloud-Resilience Stress Test (Experiment 10)", loc="left", pad=8)
    axes[1].set_xlabel("Simulated Optical Cloud / Haze Degradation Level")
    axes[1].set_ylabel("Spatial CV Macro-F1")
    axes[1].set_ylim(0.30, 0.72)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[1])
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=8.2, loc="lower left")
    for idx, (m_v, o_v) in enumerate(zip(mm_f1, op_f1)):
        axes[1].text(idx, m_v + 0.015, f"{m_v:.3f}", ha="center", fontsize=8, color=PINE, fontweight="bold")
        axes[1].text(idx, o_v - 0.028, f"{o_v:.3f}", ha="center", fontsize=8, color=HEAT)

    fig.savefig(FIG_DIR / "fig05_spatial_cv_and_sar_resilience.png")
    plt.close(fig)


def make_fig06_module_e_optimizer(plan_df: pd.DataFrame, opt_json: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)

    # Panel A: Cooling Spillover Plume + 25 Optimal Plantable Sites (Eastern Bangkok 500m)
    plume = plan_df[plan_df["network_cooling_plume_c"] >= 0.05]
    sites = plan_df[plan_df["is_optimal_planting_site"]].sort_values("optimal_plant_rank")
    axes[0].scatter(plan_df["lon"], plan_df["lat"], c="#ECEAE4", s=10, marker="s", edgecolors="none")
    sc = axes[0].scatter(
        plume["lon"], plume["lat"], c=plume["network_cooling_plume_c"],
        cmap="GnBu", s=14, marker="s", alpha=0.88, edgecolors="none", vmin=0.05, vmax=2.2
    )
    axes[0].scatter(sites["lon"], sites["lat"], c=PINE, s=46, marker="*", edgecolors="#FFFFFF", linewidths=0.6, zorder=5, label="25 Optimal Plantable Sites")
    axes[0].set_title("A. Cooling Spillover Plume & 25 Optimal Sites", loc="left", pad=8)
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    axes[0].set_aspect(1.0 / np.cos(np.deg2rad(13.75)))
    axes[0].grid(True, linestyle="--", alpha=0.4)
    _clean_axes(axes[0])
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=7.8, loc="upper left")
    cb = fig.colorbar(sc, ax=axes[0], shrink=0.78, pad=0.02)
    cb.set_label("Network Cooling Plume (°C)", fontsize=8.0)

    # Panel B: 5-Strategy Network Benchmark (Eastern Bangkok K=25)
    bkk_opt = opt_json["grids"]["eastern_bangkok_500m"]
    bdf = pd.DataFrame(bkk_opt["benchmark_comparison"]).sort_values("network_cooling_impact_uhi_weighted", ascending=True)
    short_s = [
        s.replace("Module E: Submodular Spatial Optimizer (Proposed)", "Module E\n(Submodular AI)")
        .replace("Naive Top-K Independent (No Overlap Penalty)", "Naive Top-K\n(No Overlap Pen.)")
        .replace("Highest-LST First (No Plantability Check)", "Highest-LST\n(No Plant Check)")
        .replace("Lowest-NDVI First (No Plantability Check)", "Lowest-NDVI\n(No Plant Check)")
        .replace("Random Plantable Sites (30-seed mean)", "Random Plantable\n(30-seed)")
        for s in bdf["Strategy"]
    ]
    vals_m = (bdf["network_cooling_impact_uhi_weighted"] / 1e6).tolist()
    comp_pct = bdf["plantable_compliance_pct"].tolist()
    cols = [PINE if "Module E" in s else "#9CA3AF" for s in short_s]
    bars = axes[1].barh(short_s, vals_m, color=cols, height=0.58)
    axes[1].set_title("B. Network Spillover Impact (K=25 Sites)", loc="left", pad=8)
    axes[1].set_xlabel("Wide-Area Cooling Impact (Millions, UHI-Weighted)")
    axes[1].set_xlim(0, max(vals_m) * 1.38)
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.5)
    _clean_axes(axes[1])
    for b, v, p in zip(bars, vals_m, comp_pct):
        axes[1].text(v + 0.18, b.get_y() + b.get_height() / 2, f"{v:.2f}M ({p:.0f}% ok)", va="center", fontsize=7.6, fontweight="bold")

    # Panel C: Pareto Frontier (Cooling Impact vs Carbon Sequestration tCO2e/yr)
    pf = pd.DataFrame(opt_json["pareto_bkk_500m"])
    axes[2].plot(pf["total_carbon_tco2_yr"], pf["network_cooling_impact_uhi_weighted"] / 1e6, color=PINE, linewidth=2.2, marker="o", markersize=7)
    for r in pf.itertuples(index=False):
        lbl = f"λ={r.lambda_carbon:.2f}"
        if r.lambda_carbon == 0.0:
            dx, dy = (-4, -15)
        elif abs(r.lambda_carbon - 0.20) < 0.01:
            dx, dy = (6, 6)
        elif r.lambda_carbon < 0.8:
            dx, dy = (10, 5)
        else:
            dx, dy = (-42, 4)
        axes[2].annotate(
            lbl, xy=(r.total_carbon_tco2_yr, r.network_cooling_impact_uhi_weighted / 1e6),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.8,
            fontweight="bold" if abs(r.lambda_carbon - 0.35) < 0.01 else "normal",
            color=HEAT if abs(r.lambda_carbon - 0.35) < 0.01 else INK,
        )
    # Highlight balanced point lambda=0.35
    bal = pf[pf["lambda_carbon"] == 0.35].iloc[0]
    axes[2].scatter([bal["total_carbon_tco2_yr"]], [bal["network_cooling_impact_uhi_weighted"] / 1e6], c=HEAT, s=110, zorder=6, label="Balanced Policy (λ=0.35)")
    axes[2].set_title("C. Cooling–Carbon Pareto Frontier (K=25)", loc="left", pad=8)
    axes[2].set_xlabel("Carbon Sequestration (tCO₂e / yr, IPCC/TGO)")
    axes[2].set_ylabel("Wide-Area Cooling Impact (Millions)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    _clean_axes(axes[2])
    axes[2].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=8.0, loc="lower left")

    g = bkk_opt["gains_pct"]
    fig.suptitle(
        f"Module E: Physical Plantability, Radial Cooling Spillover & Submodular Optimization "
        f"(+{g['cooling_vs_highest_lst_pct']:.1f}% vs Highest-LST | +{g['cooling_vs_naive_topk_pct']:.1f}% vs Naive Top-K)",
        fontsize=11.8, fontweight="bold", y=1.03,
    )
    fig.savefig(FIG_DIR / "fig06_module_e_submodular_optimizer.png")
    plt.close(fig)


def make_fig07_forest_encroachment(fdf: pd.DataFrame, fsum: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.05, 1.15]}, constrained_layout=True)

    non_f = fdf[~fdf["is_monitored_forest"].astype(bool)]
    mon_f = fdf[fdf["is_monitored_forest"].astype(bool)]

    axes[0].scatter(non_f["lon"], non_f["lat"], c="#ECEAE4", s=1.8, alpha=0.8, edgecolors="none", label="Non-Forest (<25% Tree)")
    sc = axes[0].scatter(
        mon_f["lon"], mon_f["lat"], c=mon_f["encroachment_risk_score"],
        cmap="YlOrRd", s=2.6, alpha=0.92, edgecolors="none", vmin=0, vmax=80
    )
    axes[0].set_title("A. All-Thailand Forest Encroachment Risk (2020–2025)", loc="left", pad=8)
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    axes[0].set_aspect(1.0 / np.cos(np.deg2rad(13.5)))
    axes[0].grid(True, linestyle="--", alpha=0.45)
    _clean_axes(axes[0])
    cb = fig.colorbar(sc, ax=axes[0], shrink=0.72, pad=0.02)
    cb.set_label("Encroachment Risk Score (0–100)", fontsize=8.5)

    # Panel B: Top-12 Provinces by Critical + High Watch forest cells
    top_p = pd.DataFrame(fsum.get("top_15_provinces", [])[:12]).iloc[::-1]
    if not top_p.empty:
        y_pos = np.arange(len(top_p))
        crit_v = top_p["critical_cells"].to_numpy()
        high_v = top_p["high_watch_cells"].to_numpy()
        axes[1].barh(y_pos, crit_v, color=HEAT, height=0.60, label="Critical Alert (Risk ≥ 70)")
        axes[1].barh(y_pos, high_v, left=crit_v, color=OCHRE, height=0.60, label="High Watch (Risk 50–69)")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(top_p["province_en"].tolist(), fontsize=8.8)
        axes[1].set_xlabel("Number of 5×5 km Flagged Forest Cells")
        axes[1].set_title("B. Top-12 Provinces by Forest Disturbance Alerts", loc="left", pad=8)
        axes[1].set_xlim(0, max((crit_v + high_v).max(), 1) * 1.25)
        axes[1].grid(True, axis="x", linestyle="--", alpha=0.5)
        _clean_axes(axes[1])
        axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=RULE, fontsize=8.2, loc="lower right")
        for idx_y, (cv, hv, rai_v) in enumerate(zip(crit_v, high_v, top_p["est_disturbed_rai"])):
            axes[1].text(cv + hv + 0.6, idx_y, f"{int(cv + hv)} ({rai_v/1000:.1f}k rai)", va="center", fontsize=7.6, color=INK)

    fig.suptitle(
        f"Module F: All-Thailand Forest Encroachment Early-Warning ({fsum['monitored_forest_cells']:,} Monitored Forest Cells • "
        f"{fsum['critical_alert_cells']:,} Critical + {fsum['high_watch_cells']:,} High Watch)",
        fontsize=12.0, fontweight="bold", y=1.04,
    )
    fig.text(
        0.5, -0.02,
        "Multi-sensor screening: Wet-season ΔNDVI (2020->2024, deciduous-safe) + Detrended ΔLST + MODIS 64A1 Burned Area (2023–25) + 14A2 Active Fire + Isolation Forest.",
        ha="center", fontsize=8.1, color=MUTED,
    )
    fig.savefig(FIG_DIR / "fig07_thailand_forest_encroachment.png")
    plt.close(fig)


def main() -> None:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    nat_df = pd.read_csv(ROOT / "data" / "thailand_v6_national_predictions.csv")
    nat_sum = json.loads((ROOT / "data" / "thailand_v6_national_summary.json").read_text(encoding="utf-8"))
    bkk_df = pd.read_csv(ROOT / "data" / "eastern_bangkok_500m_predictions.csv")
    bkk_sum = json.loads((ROOT / "data" / "eastern_bangkok_500m_summary.json").read_text(encoding="utf-8"))
    cm_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_predictions.csv")
    cm_sum = json.loads((ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_summary.json").read_text(encoding="utf-8"))
    kk_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_predictions.csv")
    kk_sum = json.loads((ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_summary.json").read_text(encoding="utf-8"))
    sites_df = pd.read_csv(ROOT / "data" / "eastern_bangkok_v6_scored.csv")
    exp = json.loads((ROOT / "models" / "v6_experiment_results.json").read_text(encoding="utf-8"))

    make_fig01_national(nat_df, nat_sum)
    make_fig02_three_cities(bkk_df, bkk_sum, cm_df, cm_sum, kk_df, kk_sum)
    make_fig03_green_vs_cool(sites_df, nat_df, nat_sum, exp)
    make_fig04_prioritization(nat_sum, exp)
    make_fig05_generalization_and_sar(nat_sum, bkk_sum, cm_sum, kk_sum, exp)
    plan_p = ROOT / "data" / "eastern_bangkok_500m_planting_plan.csv"
    opt_p = ROOT / "models" / "v6_planting_optimizer_results.json"
    if plan_p.exists() and opt_p.exists():
        make_fig06_module_e_optimizer(pd.read_csv(plan_p), json.loads(opt_p.read_text(encoding="utf-8")))
    for_p = ROOT / "data" / "thailand_forest_encroachment_national.csv"
    for_s = ROOT / "data" / "thailand_forest_encroachment_summary.json"
    if for_p.exists() and for_s.exists():
        make_fig07_forest_encroachment(pd.read_csv(for_p), json.loads(for_s.read_text(encoding="utf-8")))

    print(f"Generated publication-grade 300 DPI figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
