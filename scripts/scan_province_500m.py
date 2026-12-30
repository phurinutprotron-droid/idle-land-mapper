"""CLI helper to pre-compute real 500m x 500m multi-satellite predictions for any Thai province(s).

Usage:
    python scripts/scan_province_500m.py เชียงใหม่ ขอนแก่น ภูเก็ต
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.grid_500m_engine import run_province_500m_scan


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["เชียงใหม่", "ขอนแก่น"]
    for prov in targets:
        print(f"\n=== Scanning 500m x 500m Real Multi-Satellite Grid: {prov} ===", flush=True)
        df, summary = run_province_500m_scan(prov, half_deg=0.06, progress_cb=lambda m: print(f"  {m}", flush=True))
        print(
            f"  DONE {prov}: {summary['n_cells']} cells ({summary['area_km2']} km²) | "
            f"Spatial CV MAE={summary['spatial_cv_mae_c']}°C, R²={summary['spatial_cv_r2']} | "
            f"Veg-GEEI rho={summary['veg_geei_spearman_rho']} | Mean LST={summary['mean_lst_c']}°C",
            flush=True,
        )


if __name__ == "__main__":
    main()
