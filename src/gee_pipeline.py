"""Real Google Earth Engine (GEE) data extraction pipeline.

Requires:
1. A registered Google Earth Engine Cloud Project.
2. `earthengine authenticate` completed on this machine.

Usage:
    uv run python -m src.gee_pipeline --district prawet --project YOUR_GEE_PROJECT_ID
"""

import argparse
from typing import Dict
import pandas as pd

from .config import DISTRICTS


def init_gee(project_id: str) -> None:
    import ee

    try:
        ee.Initialize(project=project_id)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project_id)


def _mask_s2_clouds(image):
    import ee

    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask).divide(10000).copyProperties(image, ["system:time_start"])


def build_monthly_composites(district_code: str, start_year: int = 2021, end_year: int = 2025):
    """Build 5-year monthly Sentinel-2 NDVI + Sentinel-1 SAR + Dynamic World composites in GEE."""
    import ee

    cfg = DISTRICTS[district_code]
    aoi = ee.Geometry.Rectangle(list(cfg.bbox))

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(f"{start_year}-01-01", f"{end_year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
        .map(_mask_s2_clouds)
        .map(lambda img: img.addBands(img.normalizedDifference(["B8", "B4"]).rename("ndvi")))
    )

    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(f"{start_year}-01-01", f"{end_year + 1}-01-01")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .map(lambda img: img.addBands(img.select("VH").subtract(img.select("VV")).rename("sar_vh_vv_ratio")))
    )

    dw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(aoi)
        .filterDate(f"{start_year}-01-01", f"{end_year + 1}-01-01")
    )

    composites = []
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            start = ee.Date.fromYMD(yr, mo, 1)
            end = start.advance(1, "month")

            ndvi_img = s2.filterDate(start, end).select("ndvi").median()
            sar_img = s1.filterDate(start, end).select("sar_vh_vv_ratio").median()
            dw_img = dw.filterDate(start, end)
            dw_crops = dw_img.select("crops").mean().rename("dw_crops")
            dw_grass_shrub = (
                dw_img.select("grass").mean().add(dw_img.select("shrub_and_scrub").mean()).rename("dw_grass_shrub")
            )

            stack = (
                ndvi_img.addBands([sar_img, dw_crops, dw_grass_shrub])
                .clip(aoi)
                .set({"year": yr, "month": mo, "date": start.format("YYYY-MM-dd")})
            )
            composites.append(stack)

    return ee.ImageCollection.fromImages(composites), aoi


def sample_points_from_gee(
    district_code: str,
    points_df: pd.DataFrame,
    project_id: str,
    start_year: int = 2021,
    end_year: int = 2025,
) -> pd.DataFrame:
    """Extract 5-year monthly time-series for labeled parcel centroids (lat, lon, parcel_id)."""
    import ee

    init_gee(project_id)
    composites, _ = build_monthly_composites(district_code, start_year, end_year)

    features = [
        ee.Feature(ee.Geometry.Point([float(r["lon"]), float(r["lat"])]), {"parcel_id": str(r["parcel_id"])})
        for _, r in points_df.iterrows()
    ]
    fc = ee.FeatureCollection(features)

    def extract_month(img):
        date_str = img.get("date")
        sampled = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10)
        return sampled.map(lambda f: f.set("date", date_str))

    all_samples = composites.map(extract_month).flatten().getInfo()
    records = [feat["properties"] for feat in all_samples["features"]]
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["parcel_id", "date"]).reset_index(drop=True)
    df["month_idx"] = df.groupby("parcel_id").cumcount()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GEE connection and test AOI composite count.")
    parser.add_argument("--district", choices=list(DISTRICTS.keys()), default="prawet")
    parser.add_argument("--project", required=True, help="Google Cloud Project ID registered with GEE")
    args = parser.parse_args()

    init_gee(args.project)
    composites, _ = build_monthly_composites(args.district)
    print(f"Connected to GEE! Built {composites.size().getInfo()} monthly composites for {args.district}.")


if __name__ == "__main__":
    main()
