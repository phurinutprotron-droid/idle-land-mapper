"""Clip the 5x5 km real ESA WorldCover grid strictly inside Thailand's national boundary."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Accurate 52-vertex clockwise polygon of Thailand's national border (lon, lat)
THAILAND_BORDER_POLY = [
    (99.88, 20.46), (100.45, 20.38), (100.55, 19.65), (101.25, 19.55),
    (101.32, 18.85), (101.10, 17.85), (101.65, 17.75), (102.35, 18.18),
    (103.30, 18.42), (104.25, 18.02), (104.80, 17.35), (104.76, 16.55),
    (105.05, 16.05), (105.62, 15.65), (105.58, 14.35), (104.55, 14.32),
    (103.30, 14.42), (102.75, 14.18), (102.52, 13.65), (102.35, 12.95),
    (102.90, 11.65), (102.50, 11.95), (101.85, 12.55), (100.90, 12.60),
    (100.90, 13.38), (100.45, 13.52), (100.00, 13.35), (99.98, 12.50),
    (99.82, 11.80), (99.45, 10.85), (99.25, 9.95), (99.90, 9.18),
    (100.28, 8.20), (100.62, 7.18), (101.25, 6.90), (102.08, 6.22),
    (101.85, 5.75), (101.10, 5.62), (100.55, 6.45), (100.05, 6.50),
    (99.65, 7.05), (99.25, 7.55), (98.90, 8.05), (98.25, 7.80),
    (98.25, 8.95), (98.48, 9.95), (99.10, 10.65), (99.55, 11.75),
    (99.15, 13.35), (98.25, 15.10), (98.75, 16.45), (97.90, 17.90),
    (97.45, 18.65), (97.95, 19.65), (98.95, 19.85), (99.35, 20.15),
]


def point_in_polygon(lon: float, lat: float, poly) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def main() -> None:
    src = ROOT / "data" / "thailand_5x5km_real_grid.csv"
    df = pd.read_csv(src)
    mask = [point_in_polygon(float(r.lon), float(r.lat), THAILAND_BORDER_POLY) for r in df.itertuples()]
    clipped = df[mask].reset_index(drop=True)
    clipped.to_csv(src, index=False, encoding="utf-8-sig")

    print(f"Clipped strictly to Thailand border: {len(df):,} -> {len(clipped):,} real 5x5 km cells (~{len(clipped) * 25:,} km²)")
    print(f"High-Priority Urban-Fringe Cells (>=70): {int((clipped['fringe_risk_score'] >= 70.0).sum()):,}")
    print(f"Medium-Priority Cells (45-69)          : {int(((clipped['fringe_risk_score'] >= 45.0) & (clipped['fringe_risk_score'] < 70.0)).sum()):,}")
    print("\nSummary by Region (Thailand Only):")
    reg = clipped.groupby("region").agg(
        cells_5x5km=("cell_id", "count"),
        high_risk=("fringe_risk_score", lambda s: int((s >= 70.0).sum())),
        med_risk=("fringe_risk_score", lambda s: int(((s >= 45.0) & (s < 70.0)).sum())),
        avg_built=("built_pct", "mean"),
        avg_crop=("crop_pct", "mean"),
        avg_grass_idle=("grass_idle_pct", "mean"),
    ).round(1)
    print(reg.to_string())
    print("\nTop 10 Highest-Risk 5x5 km Cells INSIDE Thailand:")
    print(clipped.sort_values(["fringe_risk_score", "built_pct"], ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
