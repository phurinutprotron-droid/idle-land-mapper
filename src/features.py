"""Cloud-robust, SOTA multi-index & harmonic regression feature engineering (26 features)."""

from typing import List, Tuple
import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    "ndvi_mean",
    "ndvi_std",
    "ndvi_p10",
    "ndvi_p90",
    "ndvi_iqr",
    "ndvi_amplitude",
    "ndvi_slope_5yr",
    "harvest_cycles_per_yr",
    "early_ndvi_mean",
    "recent_ndvi_mean",
    "recent_greenup_jump",
    "max_6m_jump",
    "ndvi_low_months_ratio",
    "harmonic_amp1",
    "harmonic_amp2",
    "harmonic_rmse",
    "savi_mean",
    "soil_exposure_gap",
    "savi_to_ndvi_ratio",
    "ndbi_mean",
    "ndbi_slope_5yr",
    "sar_vh_vv_ratio_mean",
    "sar_vh_vv_std",
    "sar_recent_jump",
    "dw_crops_mean",
    "dw_grass_shrub_mean",
    "dw_crops_vs_shrub_ratio",
    "lst_mean_c",
    "lst_dry_season_c",
    "elevation_m",
    "slope_deg",
    "esa_wc_cropland",
    "esa_wc_built",
    "esa_wc_grass_shrub",
    "veg_coverage_pct",
    "coverage_deficit_from_75",
    "agri_continuity_ratio",
    "pre_jan_greenup_spike",
    "urban_surround_ratio",
    "tax_incentive_index",
    "est_price_per_sqw",
    "area_rai",
]


def fit_harmonic_regression(months: np.ndarray, values: np.ndarray) -> Tuple[float, float, float]:
    """Fit 2nd-order Fourier harmonic regression to capture annual & double-crop seasonality."""
    if len(months) < 6 or float(np.std(months)) <= 1e-9:
        return 0.0, 0.0, 0.0
    t = months / 12.0
    w1 = 2.0 * np.pi * t
    w2 = 4.0 * np.pi * t
    X = np.column_stack([np.ones_like(t), t, np.cos(w1), np.sin(w1), np.cos(w2), np.sin(w2)])
    coef, _, _, _ = np.linalg.lstsq(X, values, rcond=None)
    pred = X @ coef
    amp1 = float(np.hypot(coef[2], coef[3]))
    amp2 = float(np.hypot(coef[4], coef[5]))
    rmse = float(np.sqrt(np.mean((values - pred) ** 2)))
    return amp1, amp2, rmse


def _interp_series(series: pd.Series, fallback: float = 0.0) -> np.ndarray:
    """Linearly interpolate cloud-masked NaNs with edge fill."""
    filled = series.astype(float).interpolate(method="linear", limit_direction="both").fillna(fallback)
    return filled.to_numpy(dtype=float)


def extract_parcel_features(parcels_df: pd.DataFrame, ts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cloud-robust phenological, harmonic, spectral & contextual features per parcel."""
    rows = []
    for parcel_id, grp in ts_df.groupby("parcel_id", sort=False):
        grp = grp.sort_values("month_idx")
        months = grp["month_idx"].to_numpy(dtype=float)

        ndvi = _interp_series(grp["ndvi"], fallback=0.25)
        savi = _interp_series(grp["savi"], fallback=0.18) if "savi" in grp.columns else ndvi * 0.72
        ndbi = _interp_series(grp["ndbi"], fallback=0.0) if "ndbi" in grp.columns else np.zeros_like(ndvi)
        sar = _interp_series(grp["sar_vh_vv_ratio"], fallback=-7.5)
        dw_crops = _interp_series(grp["dw_crops"], fallback=0.2)
        dw_grass = _interp_series(grp["dw_grass_shrub"], fallback=0.4)

        ndvi_mean = float(np.mean(ndvi))
        ndvi_std = float(np.std(ndvi))
        ndvi_p10 = float(np.percentile(ndvi, 10))
        ndvi_p90 = float(np.percentile(ndvi, 90))
        ndvi_iqr = float(np.percentile(ndvi, 75) - np.percentile(ndvi, 25))
        ndvi_amp = float(np.percentile(ndvi, 95) - np.percentile(ndvi, 5))
        if len(months) >= 2 and float(np.std(months)) > 1e-9:
            slope = float(np.polyfit(months, ndvi, 1)[0]) * 12.0
            ndbi_slope = float(np.polyfit(months, ndbi, 1)[0]) * 12.0
        else:
            slope = 0.0
            ndbi_slope = 0.0

        amp1, amp2, h_rmse = fit_harmonic_regression(months, ndvi)

        # Harvest / plowing drops
        diffs = np.diff(ndvi) if len(ndvi) >= 2 else np.array([0.0])
        sharp_drops = int(np.sum(diffs < -0.14))
        years = max(1.0, len(ndvi) / 12.0)
        harvest_cycles_per_yr = sharp_drops / years

        # Sudden greenup jump (banana/lime planting detector)
        if len(ndvi) >= 24:
            early_ndvi_mean = float(np.mean(ndvi[:-18]))
            recent_ndvi_mean = float(np.mean(ndvi[-18:]))
            recent_greenup_jump = recent_ndvi_mean - early_ndvi_mean
            sar_recent_jump = float(np.mean(sar[-18:]) - np.mean(sar[:-18]))
        else:
            early_ndvi_mean = ndvi_mean
            recent_ndvi_mean = ndvi_mean
            recent_greenup_jump = 0.0
            sar_recent_jump = 0.0

        # Max 6-month rolling jump across the last 3 years
        if len(ndvi) >= 12:
            rolling6 = pd.Series(ndvi).rolling(6).mean().to_numpy()
            valid_r = rolling6[~np.isnan(rolling6)]
            max_6m_jump = float(np.max(valid_r[6:] - valid_r[:-6])) if len(valid_r) > 6 else 0.0
        else:
            max_6m_jump = 0.0

        ndvi_low_months_ratio = float(np.mean(ndvi < 0.25))
        # Legal continuity: fraction of last 36 months with NDVI >= 0.35
        recent36 = ndvi[-36:] if len(ndvi) >= 36 else ndvi
        agri_continuity_ratio = float(np.mean(recent36 >= 0.35))

        # Pre-Jan-1 tax survey spike: Nov/Dec/Jan mean NDVI minus preceding Jul-Oct mean NDVI in last 2 yrs
        cal_months = pd.to_datetime(grp["date"]).dt.month.to_numpy()
        last24_ndvi = ndvi[-24:] if len(ndvi) >= 24 else ndvi
        last24_mo = cal_months[-24:] if len(cal_months) >= 24 else cal_months
        nov_jan = last24_ndvi[np.isin(last24_mo, [11, 12, 1])]
        jul_oct = last24_ndvi[np.isin(last24_mo, [7, 8, 9, 10])]
        pre_jan_greenup_spike = (
            float(np.mean(nov_jan) - np.mean(jul_oct)) if (len(nov_jan) > 0 and len(jul_oct) > 0) else 0.0
        )

        savi_mean = float(np.mean(savi))
        soil_exposure_gap = float(ndvi_mean - savi_mean)
        savi_to_ndvi_ratio = float(savi_mean / (ndvi_mean + 0.05))
        ndbi_mean = float(np.mean(ndbi))

        sar_vh_vv_ratio_mean = float(np.mean(sar))
        sar_vh_vv_std = float(np.std(sar))

        dw_crops_mean = float(np.mean(dw_crops))
        dw_grass_shrub_mean = float(np.mean(dw_grass))
        dw_crops_vs_shrub_ratio = dw_crops_mean / (dw_grass_shrub_mean + 0.05)

        rows.append(
            {
                "parcel_id": parcel_id,
                "ndvi_mean": round(ndvi_mean, 4),
                "ndvi_std": round(ndvi_std, 4),
                "ndvi_p10": round(ndvi_p10, 4),
                "ndvi_p90": round(ndvi_p90, 4),
                "ndvi_iqr": round(ndvi_iqr, 4),
                "ndvi_amplitude": round(ndvi_amp, 4),
                "ndvi_slope_5yr": round(slope, 4),
                "harvest_cycles_per_yr": round(harvest_cycles_per_yr, 3),
                "early_ndvi_mean": round(early_ndvi_mean, 4),
                "recent_ndvi_mean": round(recent_ndvi_mean, 4),
                "recent_greenup_jump": round(recent_greenup_jump, 4),
                "max_6m_jump": round(max_6m_jump, 4),
                "ndvi_low_months_ratio": round(ndvi_low_months_ratio, 4),
                "harmonic_amp1": round(amp1, 4),
                "harmonic_amp2": round(amp2, 4),
                "harmonic_rmse": round(h_rmse, 4),
                "savi_mean": round(savi_mean, 4),
                "soil_exposure_gap": round(soil_exposure_gap, 4),
                "savi_to_ndvi_ratio": round(savi_to_ndvi_ratio, 4),
                "ndbi_mean": round(ndbi_mean, 4),
                "ndbi_slope_5yr": round(ndbi_slope, 4),
                "sar_vh_vv_ratio_mean": round(sar_vh_vv_ratio_mean, 4),
                "sar_vh_vv_std": round(sar_vh_vv_std, 4),
                "sar_recent_jump": round(sar_recent_jump, 4),
                "dw_crops_mean": round(dw_crops_mean, 4),
                "dw_grass_shrub_mean": round(dw_grass_shrub_mean, 4),
                "dw_crops_vs_shrub_ratio": round(dw_crops_vs_shrub_ratio, 4),
                "agri_continuity_ratio": round(agri_continuity_ratio, 4),
                "pre_jan_greenup_spike": round(pre_jan_greenup_spike, 4),
            }
        )

    feat_df = pd.DataFrame(rows)
    merged = parcels_df.merge(feat_df, on="parcel_id", how="inner")
    if "veg_coverage_pct" not in merged.columns:
        merged["veg_coverage_pct"] = np.clip((merged["ndvi_mean"] - 0.15) / 0.45 * 100.0, 0.0, 100.0).round(1)
    if "lst_mean_c" not in merged.columns:
        merged["lst_mean_c"] = 35.0
    if "lst_dry_season_c" not in merged.columns:
        merged["lst_dry_season_c"] = 39.0
    if "elevation_m" not in merged.columns:
        merged["elevation_m"] = 10.0
    if "slope_deg" not in merged.columns:
        merged["slope_deg"] = 1.5
    if "esa_wc_cropland" not in merged.columns:
        merged["esa_wc_cropland"] = 0
    if "esa_wc_built" not in merged.columns:
        merged["esa_wc_built"] = 0
    if "esa_wc_grass_shrub" not in merged.columns:
        merged["esa_wc_grass_shrub"] = 0
    merged["coverage_deficit_from_75"] = np.round(np.maximum(0.0, 75.0 - merged["veg_coverage_pct"]), 2)
    merged["tax_incentive_index"] = np.round(
        np.log1p(merged["est_price_per_sqw"] * merged["area_rai"]) * merged["urban_surround_ratio"], 4
    )
    return merged
