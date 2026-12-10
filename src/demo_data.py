"""Hard-boundary, confounder-rich Central Thailand dataset (12 zones, 1,200 parcels).

Includes realistic legal & remote-sensing confounders so the ML model MUST reason across
multiple features rather than relying on a single shortcut:
- `real_urban_farm`: Active farm INSIDE high-price urban zone (>=80% coverage + harvest cycles)
- `real_young_orchard`: Genuine newly planted orchard (has greenup jump, BUT >=80% coverage + low soil gap)
- `dense_green_weeds`: Idle land overgrown with dense green weeds (high NDVI, but no harvest & high grass/shrub)
- `borderline_tax_farming`: Partial banana/lime (40-74% coverage -> fails 3/4 rule) or pre-Jan-1 planting spike!
"""

from typing import Tuple
import numpy as np
import pandas as pd

from .config import DISTRICTS, MONTHS_HISTORY


def generate_demo_dataset(n_parcels: int = 1200, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (parcels_df, timeseries_df) with legal criteria features & realistic class overlap."""
    rng = np.random.default_rng(seed)
    district_keys = list(DISTRICTS.keys())
    dates = pd.date_range("2021-01-01", periods=MONTHS_HISTORY, freq="MS")

    classes = [
        "active_agriculture",
        "short_term_fallow",
        "idle_abandoned",
        "suspected_tax_farming",
    ]

    parcel_rows = []
    ts_rows = []

    for i in range(n_parcels):
        d_key = district_keys[i % len(district_keys)]
        d_cfg = DISTRICTS[d_key]
        min_lon, min_lat, max_lon, max_lat = d_cfg.bbox

        lon = float(rng.uniform(min_lon, max_lon))
        lat = float(rng.uniform(min_lat, max_lat))
        sub_x = min(1, int((lon - min_lon) / max(1e-6, (max_lon - min_lon)) * 2))
        sub_y = min(1, int((lat - min_lat) / max(1e-6, (max_lat - min_lat)) * 2))
        spatial_block = f"{d_key}_{sub_x}_{sub_y}"

        true_class = str(rng.choice(classes, p=d_cfg.class_probs))
        max_rai = 25.0 if d_cfg.base_urban_ratio > 0.55 else 45.0
        area_rai = round(float(rng.uniform(2.0, max_rai)), 1)
        p_low, p_high = d_cfg.price_sqw_range
        est_price = int(rng.integers(max(1, p_low // 500), max(2, p_high // 500)) * 500)

        border_noise = 0.035 if area_rai < 5.0 else 0.015
        base_urban = d_cfg.base_urban_ratio
        t = np.arange(MONTHS_HISTORY, dtype=float)
        rainy_season = 0.07 * np.sin(2 * np.pi * (t - 4) / 12.0)

        if true_class == "active_agriculture":
            est_idle_years = 0
            r_sub = rng.random()
            if r_sub < 0.22:
                # Confounder 1: Real urban farm (high urban surround, high price, BUT >=78% coverage + cycles!)
                subtype = "real_urban_farm"
                urban_ratio = float(np.clip(base_urban + rng.normal(0.14, 0.10), 0.45, 0.94))
                veg_coverage_pct = float(np.clip(rng.normal(86.0, 6.5), 72.0, 99.0))
                wave = rng.uniform(0.14, 0.22) * np.sin(2 * np.pi * 2 * (t + rng.uniform(0, 6)) / 12.0)
                ndvi = 0.50 + wave + rng.normal(0, 0.06 + border_noise, MONTHS_HISTORY)
                for m in range(5, MONTHS_HISTORY, 6):
                    ndvi[m] -= rng.uniform(0.10, 0.18)
                savi = ndvi * rng.uniform(0.74, 0.84) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(-0.08 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.35, 0.22)
                dw_crops = np.clip(0.54 + rng.normal(0, 0.14, MONTHS_HISTORY), 0.10, 0.96)
                dw_grass_shrub = np.clip(0.24 + rng.normal(0, 0.10, MONTHS_HISTORY), 0.04, 0.65)
                sar_ratio = np.clip(-6.6 + rng.normal(0, 0.9, MONTHS_HISTORY), -9.8, -3.5)
            elif r_sub < 0.44:
                # Confounder 2: Real newly planted orchard (has greenup jump, BUT >=78% coverage & dense SAVI!)
                subtype = "real_young_orchard"
                urban_ratio = float(np.clip(base_urban - rng.normal(0.05, 0.14), 0.10, 0.80))
                veg_coverage_pct = float(np.clip(rng.normal(84.0, 7.0), 70.0, 98.0))
                plant_m = int(rng.integers(22, 42))
                ndvi = np.full(MONTHS_HISTORY, rng.uniform(0.28, 0.38)) + rainy_season + rng.normal(0, 0.05 + border_noise, MONTHS_HISTORY)
                ramp = np.linspace(0.0, rng.uniform(0.18, 0.30), MONTHS_HISTORY - plant_m)
                ndvi[plant_m:] += ramp
                savi = ndvi * rng.uniform(0.75, 0.85) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(-0.15 + rng.normal(0, 0.08, MONTHS_HISTORY), -0.45, 0.18)
                dw_crops = np.clip(0.46 + rng.normal(0, 0.14, MONTHS_HISTORY), 0.10, 0.92)
                dw_grass_shrub = np.clip(0.26 + rng.normal(0, 0.10, MONTHS_HISTORY), 0.04, 0.68)
                sar_ratio = np.clip(-6.0 + rng.normal(0, 0.85, MONTHS_HISTORY), -9.2, -3.0)
            elif r_sub < 0.68:
                subtype = "perennial_orchard"
                urban_ratio = float(np.clip(base_urban - rng.normal(0.12, 0.14), 0.06, 0.76))
                veg_coverage_pct = float(np.clip(rng.normal(90.0, 5.5), 76.0, 100.0))
                ndvi = rng.uniform(0.55, 0.72) + 0.05 * np.sin(2 * np.pi * (t - 5) / 12.0) + rng.normal(0, 0.05 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.77, 0.87) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(-0.22 + rng.normal(0, 0.08, MONTHS_HISTORY), -0.50, 0.12)
                dw_crops = np.clip(0.48 + rng.normal(0, 0.15, MONTHS_HISTORY), 0.10, 0.95)
                dw_grass_shrub = np.clip(0.22 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.03, 0.62)
                sar_ratio = np.clip(-5.7 + rng.normal(0, 0.85, MONTHS_HISTORY), -8.8, -2.8)
            else:
                subtype = "seasonal_crop"
                urban_ratio = float(np.clip(base_urban - rng.normal(0.14, 0.14), 0.04, 0.72))
                veg_coverage_pct = float(np.clip(rng.normal(85.0, 7.5), 68.0, 99.0))
                cycles = int(rng.choice([1, 2]))
                wave = rng.uniform(0.14, 0.24) * np.sin(2 * np.pi * cycles * (t + rng.uniform(0, 6)) / 12.0)
                ndvi = 0.47 + wave + rng.normal(0, 0.06 + border_noise, MONTHS_HISTORY)
                for m in range(5, MONTHS_HISTORY, 12 // cycles):
                    ndvi[m] -= rng.uniform(0.11, 0.21)
                savi = ndvi * rng.uniform(0.72, 0.83) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(-0.15 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.45, 0.22)
                dw_crops = np.clip(0.56 + rng.normal(0, 0.15, MONTHS_HISTORY), 0.08, 0.98)
                dw_grass_shrub = np.clip(0.24 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.03, 0.68)
                sar_ratio = np.clip(-6.5 + rng.normal(0, 0.9, MONTHS_HISTORY), -9.6, -3.5)

        elif true_class == "short_term_fallow":
            subtype = "fallow_1_2yr"
            urban_ratio = float(np.clip(base_urban - rng.normal(0.06, 0.15), 0.06, 0.82))
            est_idle_years = int(rng.integers(1, 3))
            veg_coverage_pct = float(np.clip(rng.normal(52.0, 14.0), 20.0, 82.0))
            ndvi = 0.43 + 0.15 * np.sin(2 * np.pi * t / 12.0) + rng.normal(0, 0.06 + border_noise, MONTHS_HISTORY)
            for m in range(6, 42, 12):
                ndvi[m] -= rng.uniform(0.09, 0.18)
            fallow_start = int(rng.integers(36, 50))
            ndvi[fallow_start:] = 0.29 + rainy_season[fallow_start:] + rng.normal(0, 0.06, MONTHS_HISTORY - fallow_start)
            savi = ndvi * rng.uniform(0.65, 0.77) + rng.normal(0, 0.035, MONTHS_HISTORY)
            ndbi = np.clip(-0.06 + rng.normal(0, 0.10, MONTHS_HISTORY), -0.35, 0.30)
            dw_crops = np.clip(0.42 + rng.normal(0, 0.15, MONTHS_HISTORY), 0.05, 0.90)
            dw_crops[fallow_start:] *= 0.50
            dw_grass_shrub = np.clip(0.39 + rng.normal(0, 0.12, MONTHS_HISTORY), 0.08, 0.85)
            sar_ratio = np.clip(-7.2 + rng.normal(0, 0.95, MONTHS_HISTORY), -10.8, -4.0)

        elif true_class == "idle_abandoned":
            urban_ratio = float(np.clip(base_urban + rng.normal(0.03, 0.16), 0.10, 0.94))
            est_idle_years = int(rng.integers(3, 8))
            r_sub = rng.random()
            if r_sub < 0.30:
                subtype = "bare_landbank"
                veg_coverage_pct = float(np.clip(rng.normal(14.0, 9.0), 0.0, 38.0))
                ndvi = rng.uniform(0.10, 0.23) + rainy_season * 0.4 + rng.normal(0, 0.045 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.58, 0.72) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(0.09 + np.linspace(0, 0.06, MONTHS_HISTORY) + rng.normal(0, 0.08, MONTHS_HISTORY), -0.15, 0.45)
                dw_crops = np.clip(0.09 + rng.normal(0, 0.06, MONTHS_HISTORY), 0.01, 0.38)
                dw_grass_shrub = np.clip(0.42 + rng.normal(0, 0.12, MONTHS_HISTORY), 0.10, 0.85)
                sar_ratio = np.clip(-8.9 + rng.normal(0, 0.95, MONTHS_HISTORY), -12.0, -5.5)
            elif r_sub < 0.58:
                # Confounder 3: Dense green Mimosa/Kudzu weeds on idle land (high NDVI & coverage, but grass/shrub!)
                subtype = "dense_green_weeds"
                veg_coverage_pct = float(np.clip(rng.normal(76.0, 12.0), 45.0, 96.0))
                ndvi = rng.uniform(0.42, 0.56) + rainy_season * 1.1 + rng.normal(0, 0.055 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.66, 0.76) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(-0.08 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.32, 0.25)
                dw_crops = np.clip(0.18 + rng.normal(0, 0.10, MONTHS_HISTORY), 0.02, 0.52)
                dw_grass_shrub = np.clip(0.66 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.28, 0.96)
                sar_ratio = np.clip(-7.8 + rng.normal(0, 0.95, MONTHS_HISTORY), -11.0, -4.8)
            else:
                subtype = "overgrown_shrub"
                veg_coverage_pct = float(np.clip(rng.normal(46.0, 15.0), 15.0, 78.0))
                base = rng.uniform(0.22, 0.38)
                ndvi = base + np.linspace(0.0, rng.uniform(0.02, 0.14), MONTHS_HISTORY) + rainy_season + rng.normal(0, 0.055 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.63, 0.75) + rng.normal(0, 0.035, MONTHS_HISTORY)
                ndbi = np.clip(0.01 + rng.normal(0, 0.10, MONTHS_HISTORY), -0.25, 0.35)
                dw_crops = np.clip(0.16 + rng.normal(0, 0.10, MONTHS_HISTORY), 0.01, 0.50)
                dw_grass_shrub = np.clip(0.58 + rng.normal(0, 0.12, MONTHS_HISTORY), 0.18, 0.95)
                sar_ratio = np.clip(-8.1 + rng.normal(0, 0.95, MONTHS_HISTORY), -11.5, -5.0)

        else:  # suspected_tax_farming
            urban_ratio = float(np.clip(base_urban + rng.normal(0.10, 0.14), 0.28, 0.96))
            est_idle_years = int(rng.integers(3, 7))
            r_sub = rng.random()
            if r_sub < 0.45:
                # Sudden banana/lime planting right before Jan 1 tax survey!
                subtype = "pre_jan_banana_spike"
                veg_coverage_pct = float(np.clip(rng.normal(54.0, 13.0), 22.0, 74.0))  # fails 75% 3/4 rule!
                plant_month = int(rng.choice([34, 46, 56]))  # Nov/Dec before Jan 1 survey
                ndvi = np.full(MONTHS_HISTORY, rng.uniform(0.17, 0.30)) + rainy_season * 0.7 + rng.normal(0, 0.05 + border_noise, MONTHS_HISTORY)
                jump = rng.uniform(0.11, 0.24)
                ndvi[plant_month:] += jump
                savi = ndvi * rng.uniform(0.56, 0.69) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(0.05 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.20, 0.38)
                dw_crops = np.clip(0.18 + rng.normal(0, 0.10, MONTHS_HISTORY), 0.02, 0.55)
                dw_crops[plant_month:] = np.clip(0.30 + rng.normal(0, 0.11, MONTHS_HISTORY - plant_month), 0.05, 0.62)
                dw_grass_shrub = np.clip(0.47 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.10, 0.90)
                sar_ratio = np.clip(-7.7 + rng.normal(0, 0.9, MONTHS_HISTORY), -10.6, -4.6)
            elif r_sub < 0.75:
                # Borderline partial planting (55-74% coverage, sparse banana/lime rows, high soil gap)
                subtype = "partial_under_75_banana"
                veg_coverage_pct = float(np.clip(rng.normal(62.0, 9.0), 38.0, 74.5))
                ndvi = rng.uniform(0.33, 0.48) + rainy_season * 0.6 + rng.normal(0, 0.05 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.55, 0.67) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(0.04 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.20, 0.35)
                dw_crops = np.clip(0.28 + rng.normal(0, 0.12, MONTHS_HISTORY), 0.05, 0.64)
                dw_grass_shrub = np.clip(0.44 + rng.normal(0, 0.12, MONTHS_HISTORY), 0.10, 0.85)
                sar_ratio = np.clip(-7.4 + rng.normal(0, 0.9, MONTHS_HISTORY), -10.4, -4.6)
            else:
                # Potted / neglected fake orchard (planted then neglected -> NDVI decays or stays erratic)
                subtype = "neglected_fake_orchard"
                veg_coverage_pct = float(np.clip(rng.normal(48.0, 14.0), 18.0, 76.0))
                ndvi = rng.uniform(0.36, 0.48) - np.linspace(0.0, rng.uniform(0.08, 0.18), MONTHS_HISTORY) + rainy_season * 0.8 + rng.normal(0, 0.055 + border_noise, MONTHS_HISTORY)
                savi = ndvi * rng.uniform(0.56, 0.68) + rng.normal(0, 0.03, MONTHS_HISTORY)
                ndbi = np.clip(0.06 + rng.normal(0, 0.09, MONTHS_HISTORY), -0.18, 0.38)
                dw_crops = np.clip(0.24 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.04, 0.58)
                dw_grass_shrub = np.clip(0.48 + rng.normal(0, 0.11, MONTHS_HISTORY), 0.12, 0.88)
                sar_ratio = np.clip(-7.6 + rng.normal(0, 0.9, MONTHS_HISTORY), -10.5, -4.7)

        ndvi = np.clip(ndvi, 0.02, 0.92)
        savi = np.clip(savi, 0.01, 0.85)
        parcel_id = f"CTR-{d_key[:4].upper()}-{i + 1:04d}"

        for m_idx in range(MONTHS_HISTORY):
            cal_month = dates[m_idx].month
            cloud_p = 0.22 if 5 <= cal_month <= 10 else 0.04
            is_cloud = rng.random() < cloud_p
            ts_rows.append(
                {
                    "parcel_id": parcel_id,
                    "month_idx": m_idx,
                    "date": dates[m_idx],
                    "ndvi": np.nan if is_cloud else round(float(ndvi[m_idx]), 4),
                    "savi": np.nan if is_cloud else round(float(savi[m_idx]), 4),
                    "ndbi": np.nan if is_cloud else round(float(ndbi[m_idx]), 4),
                    "sar_vh_vv_ratio": round(float(sar_ratio[m_idx]), 3),
                    "dw_crops": np.nan if is_cloud else round(float(dw_crops[m_idx]), 4),
                    "dw_grass_shrub": np.nan if is_cloud else round(float(dw_grass_shrub[m_idx]), 4),
                }
            )

        # Multi-satellite attributes: Landsat 8/9 Thermal LST (°C), Copernicus DEM, ESA WorldCover 10m
        if true_class == "active_agriculture":
            lst_mean = float(np.clip(rng.normal(32.5, 2.2), 26.0, 39.0))
            lst_dry = float(np.clip(lst_mean + rng.uniform(2.5, 5.5), 29.0, 44.0))
            esa_crop = int(rng.random() < 0.78)
            esa_built = int((not esa_crop) and (rng.random() < 0.12))
            esa_grass = int((not esa_crop) and (not esa_built))
        elif true_class == "short_term_fallow":
            lst_mean = float(np.clip(rng.normal(35.8, 2.4), 29.0, 43.0))
            lst_dry = float(np.clip(lst_mean + rng.uniform(3.5, 6.5), 32.0, 47.0))
            esa_crop = int(rng.random() < 0.48)
            esa_built = int((not esa_crop) and (rng.random() < 0.15))
            esa_grass = int((not esa_crop) and (not esa_built))
        elif true_class == "idle_abandoned":
            lst_mean = float(np.clip(rng.normal(39.2, 2.8), 32.0, 48.0))
            lst_dry = float(np.clip(lst_mean + rng.uniform(4.0, 7.5), 35.0, 52.0))
            esa_crop = int(rng.random() < 0.14)
            esa_built = int((not esa_crop) and (rng.random() < 0.35))
            esa_grass = int((not esa_crop) and (not esa_built))
        else:  # suspected_tax_farming (hot urban island + sparse unirrigated canopy)
            lst_mean = float(np.clip(rng.normal(38.4, 2.6), 31.0, 47.0))
            lst_dry = float(np.clip(lst_mean + rng.uniform(3.8, 7.0), 34.0, 51.0))
            esa_crop = int(rng.random() < 0.26)
            esa_built = int((not esa_crop) and (rng.random() < 0.38))
            esa_grass = int((not esa_crop) and (not esa_built))

        # Regional Copernicus DEM elevation/slope profile
        if d_cfg.subregion == "ภาคเหนือ":
            elev_m = float(np.clip(rng.normal(320.0, 90.0), 120.0, 800.0))
            slope_deg = float(np.clip(rng.exponential(4.5), 0.3, 22.0))
        elif d_cfg.subregion == "ภาคตะวันออกเฉียงเหนือ":
            elev_m = float(np.clip(rng.normal(190.0, 55.0), 90.0, 450.0))
            slope_deg = float(np.clip(rng.exponential(2.2), 0.2, 14.0))
        elif d_cfg.subregion == "ภาคใต้ และตะวันตก":
            elev_m = float(np.clip(rng.normal(45.0, 35.0), 2.0, 260.0))
            slope_deg = float(np.clip(rng.exponential(3.2), 0.2, 18.0))
        else:
            elev_m = float(np.clip(rng.normal(6.5, 5.0), 1.0, 45.0))
            slope_deg = float(np.clip(rng.exponential(1.2), 0.1, 8.0))

        parcel_rows.append(
            {
                "parcel_id": parcel_id,
                "district_code": d_key,
                "district_name": d_cfg.name_th,
                "subregion": d_cfg.subregion,
                "spatial_block": spatial_block,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "area_rai": area_rai,
                "est_price_per_sqw": est_price,
                "urban_surround_ratio": round(urban_ratio, 3),
                "veg_coverage_pct": round(veg_coverage_pct, 1),
                "lst_mean_c": round(lst_mean, 1),
                "lst_dry_season_c": round(lst_dry, 1),
                "elevation_m": round(elev_m, 1),
                "slope_deg": round(slope_deg, 2),
                "esa_wc_cropland": esa_crop,
                "esa_wc_built": esa_built,
                "esa_wc_grass_shrub": esa_grass,
                "est_idle_years": est_idle_years,
                "subtype": subtype,
                "true_class": true_class,
            }
        )

    return pd.DataFrame(parcel_rows), pd.DataFrame(ts_rows)
