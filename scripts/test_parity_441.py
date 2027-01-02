"""Exhaustive 441-combination Python vs Cloudflare Edge JS Parity Test.
Tests 3 cities x 7 K values (5..35) x 21 lambda values (0.00..1.00) = 441 combinations.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.planting_optimizer import optimize_planting_network

CITIES = [
    ("eastern_bangkok", ROOT / "data" / "eastern_bangkok_500m_predictions.csv"),
    ("chiang_mai", ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_predictions.csv"),
    ("khon_kaen", ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_predictions.csv"),
]
KS = [5, 10, 15, 20, 25, 30, 35]
LAMS = [round(i * 0.05, 2) for i in range(21)]

NODE_SCRIPT = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/export default \{[\s\S]*$/, '');
const ctx = { Math, Float64Array, Uint8Array, Int32Array, Map, Set, Array, Number, String, Object, Date, JSON, console };
vm.createContext(ctx);
vm.runInContext(code + '\nthis._run = runModuleEEdge;', ctx);
const cities = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const Ks = [5,10,15,20,25,30,35];
const Lams = Array.from({length:21}, (_,i) => Math.round(i*5)/100);
const out = {};
for (const ck of ['eastern_bangkok','chiang_mai','khon_kaen']) {
  for (const k of Ks) {
    for (const lam of Lams) {
      const r = ctx._run(cities[ck], k, lam);
      out[`${ck}|${k}|${lam.toFixed(2)}`] = {
        ids: r.sites.map(s => s.cell_id),
        trees: r.total_est_trees,
        ha: r.total_plantable_area_ha,
        pop: r.optimal_portfolio.total_cooled_residents,
        carb: r.optimal_portfolio.total_carbon_tco2_yr,
        gain_lst: r.gains_pct.cooling_vs_highest_lst_pct,
        gain_naive: r.gains_pct.cooling_vs_naive_topk_pct,
      };
    }
  }
}
process.stdout.write(JSON.stringify(out));
"""


def main() -> None:
    proc = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(ROOT / "site" / "_worker.js"), str(ROOT / "site" / "data" / "cities_500m.json")],
        capture_output=True, text=True, check=True,
    )
    js_all = json.loads(proc.stdout)

    total = 0
    mismatches = []
    for ck, csv_path in CITIES:
        df = pd.read_csv(csv_path)
        for k in KS:
            for lam in LAMS:
                total += 1
                enr, sel, s = optimize_planting_network(df, k_sites=k, carbon_weight=lam, scale="500m", run_benchmarks=True)
                op = s["optimal_portfolio"]
                g = s["gains_pct"]
                py_ids = [str(enr.iloc[i]["cell_id"]) for i in sel]
                key = f"{ck}|{k}|{lam:.2f}"
                js = js_all[key]
                diffs = []
                if py_ids != js["ids"]:
                    diffs.append("ids")
                if abs(s["total_est_trees"] - js["trees"]) > 0:
                    diffs.append(f"trees({s['total_est_trees']} vs {js['trees']})")
                if abs(s["total_plantable_area_ha"] - js["ha"]) > 0.05:
                    diffs.append(f"ha({s['total_plantable_area_ha']} vs {js['ha']})")
                if abs(op["total_cooled_residents"] - js["pop"]) > 1:
                    diffs.append(f"pop({op['total_cooled_residents']} vs {js['pop']})")
                if abs(op["total_carbon_tco2_yr"] - js["carb"]) > 0.15:
                    diffs.append(f"carb({op['total_carbon_tco2_yr']} vs {js['carb']})")
                if abs(g["cooling_vs_highest_lst_pct"] - js["gain_lst"]) > 0.15:
                    diffs.append(f"gain_lst({g['cooling_vs_highest_lst_pct']} vs {js['gain_lst']})")
                if abs(g["cooling_vs_naive_topk_pct"] - js["gain_naive"]) > 0.15:
                    diffs.append(f"gain_naive({g['cooling_vs_naive_topk_pct']} vs {js['gain_naive']})")
                if diffs:
                    mismatches.append((key, diffs))

    print(f"PARITY TEST COMPLETE: {total - len(mismatches)}/{total} EXACT MATCH (mismatches={len(mismatches)})")
    for key, d in mismatches[:15]:
        print("  DIFF:", key, d)
    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
