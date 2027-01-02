"""Pre-compute real Same-Season Sentinel-2 L2A pixel-level Before/After change packs
(Baseline NDVI, Recent NDVI, ΔNDVI, USGS dNBR Burn Severity, and Exact Changed Patches)
for all Top-40 Thailand Forest & Fire Hotspots in Module F (`site/data/forest_hotspots/`).

100% real satellite pixels from Element84 Earth Search Sentinel-2 L2A COGs (zero synthetic data).
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forest_encroachment import verify_forest_hotspot_10m

SITE_DATA = ROOT / "site" / "data"
OUT_DIR = SITE_DATA / "forest_hotspots"


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _downsample_2x_quant(arr: np.ndarray, scale: float = 100.0) -> List[List[int | None]]:
    """Downsample 100x100 (20m) -> 50x50 (40m) with NaN-safe 2x2 mean and integer quantization."""
    h, w = arr.shape
    h2, w2 = h // 2, w // 2
    reshaped = arr[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    with np.errstate(invalid="ignore"):
        blk = np.nanmean(reshaped, axis=(1, 3))
    out: List[List[int | None]] = []
    for r in range(h2):
        row: List[int | None] = []
        for c in range(w2):
            v = float(blk[r, c])
            row.append(None if not math.isfinite(v) else int(round(v * scale)))
        out.append(row)
    return out


def _process_one(alert: Dict[str, Any]) -> Dict[str, Any]:
    cid = str(alert["cell_id"])
    t0 = time.time()
    vres = verify_forest_hotspot_10m(
        float(alert["lat"]),
        float(alert["lon"]),
        half_m=1000.0,
        season_mode="auto",
    )
    if not vres.get("ok"):
        return {"cell_id": cid, "ok": False, "error": vres.get("error", "failed")}

    lats_100 = vres["grid_lats"]
    lons_100 = vres["grid_lons"]
    lats_50 = [round(0.5 * (lats_100[2 * i] + lats_100[2 * i + 1]), 5) for i in range(len(lats_100) // 2)]
    lons_50 = [round(0.5 * (lons_100[2 * i] + lons_100[2 * i + 1]), 5) for i in range(len(lons_100) // 2)]

    pack = {
        "ok": True,
        "cell_id": cid,
        "province_th": alert["province_th"],
        "region_th": alert["region_th"],
        "complex": alert["complex"],
        "lat": alert["lat"],
        "lon": alert["lon"],
        "utm_crs": vres["utm_crs"],
        "window_km": vres["window_km"],
        "pixel_size_m_native": 20,
        "pixel_size_m_web": 40,
        "matched_season_label": vres["matched_season_label"],
        "mean_doy_gap_days": vres["mean_doy_gap_days"],
        "baseline_scenes": vres["baseline_scenes"],
        "recent_scenes": vres["recent_scenes"],
        "mean_ndvi_base": vres["mean_ndvi_base"],
        "mean_ndvi_recent": vres["mean_ndvi_recent"],
        "mean_delta_ndvi": vres["mean_delta_ndvi"],
        "median_delta_ndvi": vres["median_delta_ndvi"],
        "mean_delta_nbr": vres["mean_delta_nbr"],
        "mean_dnbr": vres["mean_dnbr"],
        "p95_dnbr": vres["p95_dnbr"],
        "cleared_ha": vres["cleared_ha"],
        "cleared_rai": vres["cleared_rai"],
        "cleared_pct_of_window": vres["cleared_pct_of_window"],
        "burn_ha": vres["burn_ha"],
        "burn_rai": vres["burn_rai"],
        "burn_pct_of_window": vres["burn_pct_of_window"],
        "regrowth_rai": vres["regrowth_rai"],
        "class_breakdown_pct": vres["class_breakdown_pct"],
        "changed_patches": vres["changed_patches"],
        "lats": lats_50,
        "lons": lons_50,
        "ndvi_base_q": _downsample_2x_quant(vres["ndvi_base"], 100.0),
        "ndvi_recent_q": _downsample_2x_quant(vres["ndvi_recent"], 100.0),
        "dnbr_q": _downsample_2x_quant(vres["dnbr"], 100.0),
    }

    txt = json.dumps(_sanitize(pack), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (OUT_DIR / f"{cid}.json").write_text(txt, encoding="utf-8")
    return {
        "cell_id": cid,
        "ok": True,
        "kb": round(len(txt.encode("utf-8")) / 1024.0, 1),
        "patches": len(vres["changed_patches"]),
        "cleared_rai": vres["cleared_rai"],
        "burn_rai": vres["burn_rai"],
        "doy_gap": vres["mean_doy_gap_days"],
        "sec": round(time.time() - t0, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod_f = json.loads((SITE_DATA / "forest_module_f.json").read_text(encoding="utf-8"))
    alerts: List[Dict[str, Any]] = mod_f["top_40_alerts"]
    print(f"Fetching real Sentinel-2 L2A Same-Season change packs for {len(alerts)} hotspots...")

    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_process_one, a): a["cell_id"] for a in alerts}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res["ok"]:
                print(
                    f"  [OK] {res['cell_id']}: {res['kb']} KB | {res['patches']} patches | "
                    f"cleared={res['cleared_rai']} rai, burn={res['burn_rai']} rai | "
                    f"|dDOY|={res['doy_gap']}d ({res['sec']}s)"
                )
            else:
                print(f"  [WARN] {res['cell_id']}: {res.get('error')}")

    ok_ids = sorted(r["cell_id"] for r in results if r["ok"])
    total_kb = round(sum(r.get("kb", 0.0) for r in results if r["ok"]), 1)
    idx_txt = json.dumps({"available_cell_ids": ok_ids, "count": len(ok_ids)}, allow_nan=False)
    (OUT_DIR / "index.json").write_text(idx_txt, encoding="utf-8")
    print(f"Done: {len(ok_ids)}/{len(alerts)} hotspot packs saved ({total_kb} KB total) in {OUT_DIR}")


if __name__ == "__main__":
    main()
