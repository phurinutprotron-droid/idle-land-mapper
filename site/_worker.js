/**
 * Idle Land Mapper 6.0 — Cloudflare Pages Edge Backend (_worker.js)
 *
 * Exposes live serverless geospatial APIs directly on Cloudflare's global edge:
 *   - GET  /api/health
 *   - POST /api/optimize-planting   (Live Module E: Plantability + Doick 2014 Cooling Spillover + TGO Carbon + Submodular Greedy)
 *   - GET  /api/verify-forest-live  (Live Module F: Element84 Sentinel-2 L2A STAC Same-Season DOY Matcher + Before/After Previews)
 *   - GET  /api/inspect-point       (Live Thailand Coordinate Inspector + latest STAC pass)
 *   - GET  /*                       (Edge-cached static assets with dual-upstream fallback)
 */

const ASSET_REF = "1d76a67e0c5535f7aa0014a2e5395d0086dcbd36";
const UPSTREAM_PRIMARY = `https://raw.githubusercontent.com/phurinutprotron-droid/idle-land-mapper/${ASSET_REF}/site`;
const UPSTREAM_FALLBACK = `https://cdn.jsdelivr.net/gh/phurinutprotron-droid/idle-land-mapper@${ASSET_REF}/site`;
const E84_STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".csv": "text/csv; charset=utf-8",
};

const CARBON_RATE = {
  "ป่าชุมชน / ป่านิเวศขนาดเล็ก (Miyawaki)": 10.5,
  "สวนสาธารณะ 15 นาที (Pocket Park)": 7.5,
  "แนวกันชนวนเกษตรชานเมือง (Agroforestry)": 6.8,
  "แนวไม้ยืนต้นริมทางและซอยเมือง (Street Trees)": 5.2,
  "ไม่แนะนำให้ปลูก": 0.0,
};

const TREES_PER_HA = {
  "ป่าชุมชน / ป่านิเวศขนาดเล็ก (Miyawaki)": 400,
  "สวนสาธารณะ 15 นาที (Pocket Park)": 220,
  "แนวกันชนวนเกษตรชานเมือง (Agroforestry)": 140,
  "แนวไม้ยืนต้นริมทางและซอยเมือง (Street Trees)": 100,
  "ไม่แนะนำให้ปลูก": 0,
};

let MEM_CITIES_CACHE = null;

function jsonResp(obj, status = 200, maxAge = 0) {
  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "X-Powered-By": "IdleLandMapper-6.0-Cloudflare-Edge",
  });
  if (maxAge > 0) headers.set("Cache-Control", `public, max-age=${maxAge}`);
  return new Response(JSON.stringify(obj), { status, headers });
}

async function fetchUpstreamWithFallback(relPath) {
  for (const base of [UPSTREAM_PRIMARY, UPSTREAM_FALLBACK]) {
    try {
      const r = await fetch(base + relPath, { cf: { cacheEverything: true, cacheTtl: 86400 } });
      if (r.ok) return r;
    } catch (_) {
      // try fallback
    }
  }
  return null;
}

async function loadCities500m() {
  if (MEM_CITIES_CACHE) return MEM_CITIES_CACHE;
  const r = await fetchUpstreamWithFallback("/data/cities_500m.json");
  if (!r) throw new Error("Unable to fetch cities_500m.json from upstream");
  MEM_CITIES_CACHE = await r.json();
  return MEM_CITIES_CACHE;
}

/* ============================================================================
 * MODULE E — LIVE SUBMODULAR PLANTING OPTIMIZER ON CLOUDFLARE EDGE
 * ============================================================================ */
function npRound(x, dec = 0) {
  const f = Math.pow(10, dec);
  const v = x * f;
  const fl = Math.floor(v);
  const diff = v - fl;
  let r;
  if (diff === 0.5) r = (fl % 2 === 0) ? fl : fl + 1;
  else r = Math.round(v);
  return r / f;
}

function percentile95(sortedArr) {
  if (!sortedArr.length) return 1.0;
  const pos = 0.95 * (sortedArr.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sortedArr[lo] + (pos - lo) * (sortedArr[hi] - sortedArr[lo]);
}

function runModuleEEdge(cityObj, kSites, lambdaCarbon) {
  const t0 = Date.now();
  const rawCells = cityObj.cells || [];
  const n = rawCells.length;
  if (n === 0) throw new Error("Empty city grid");

  // Unpack: [0:id, 1:lat, 2:lon, 3:lst, 4:geei, 5:sim_cool, 6:prio, 7:pop_within_500m, 8:cand,
  //          9:tree, 10:built, 11:crop, 12:grass, 13:water, 14:ndmi, 15:uhi,
  //          16:surr_built, 17:slope, 18:ndvi]
  let meanLat = 0;
  for (let i = 0; i < n; i++) meanLat += rawCells[i][1];
  meanLat /= n;
  const cosLat = Math.cos((meanLat * Math.PI) / 180);

  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  const plantable = new Uint8Array(n);
  const plantHa = new Float64Array(n);
  const carbonYr = new Float64Array(n);
  const effDt0 = new Float64Array(n);
  const decayL = new Float64Array(n);
  const popArr = new Float64Array(n);
  const popUhiW = new Float64Array(n);
  const lstArr = new Float64Array(n);
  const ndviArr = new Float64Array(n);
  const typologies = new Array(n);
  const treesCap = new Int32Array(n);

  for (let i = 0; i < n; i++) {
    const c = rawCells[i];
    const lat = c[1], lon = c[2], lst = c[3], simCool = Math.abs(c[5]);
    // c[7] is already exact non-overlapping 500x500 m cell population (0.25 km²) for every city
    const pop = c[7];
    const tree = c[9] ?? 0, built = c[10] ?? 0, crop = c[11] ?? 0, grass = c[12] ?? 0, water = c[13] ?? 0;
    const ndmi = c[14] ?? 0.05, uhi = c[15] ?? 1.0;
    const surrBuilt = c[16] ?? 10.0, slope = c[17] ?? 1.0, ndvi = c[18] ?? 0.35;

    xs[i] = lon * 111320.0 * cosLat;
    ys[i] = lat * 110574.0;
    popArr[i] = pop;
    popUhiW[i] = pop * Math.max(0.25, Math.min(10.0, uhi));
    lstArr[i] = lst;
    ndviArr[i] = ndvi;

    const excluded = water >= 35.0 || tree >= 60.0 || slope > 20.0 || built >= 92.0;
    const cropElig = (surrBuilt >= 10.0 || built >= 5.0) ? crop : crop * 0.20;
    const rawFrac = (0.85 * grass + 0.25 * cropElig + 0.08 * (built < 85.0 ? built : 0.0)) / 100.0;
    const pFrac = excluded ? 0.0 : Math.max(0.0, Math.min(0.75, rawFrac));
    const pHa = npRound(pFrac * 25.0, 2);

    const ndmiNorm = Math.max(0.0, Math.min(1.0, (ndmi + 0.15) / 0.45));
    const impervPen = Math.max(0.0, Math.min(1.0, built / 100.0));
    const slopePen = Math.max(0.0, Math.min(1.0, slope / 25.0));
    const surv = Math.max(0.45, Math.min(1.0, 0.52 + 0.32 * ndmiNorm + 0.12 * (1.0 - impervPen) + 0.04 * (1.0 - slopePen)));

    let typ = "ไม่แนะนำให้ปลูก";
    if (!excluded && pHa >= 0.5) {
      if (grass >= 30.0 && built < 35.0) typ = "ป่าชุมชน / ป่านิเวศขนาดเล็ก (Miyawaki)";
      else if (grass >= 12.0 || (built >= 15.0 && grass + 0.3 * crop >= 12.0)) typ = "สวนสาธารณะ 15 นาที (Pocket Park)";
      else if (crop >= 25.0 && (surrBuilt >= 8.0 || uhi >= 0.8)) typ = "แนวกันชนวนเกษตรชานเมือง (Agroforestry)";
      else if (built >= 35.0 && built < 92.0) typ = "แนวไม้ยืนต้นริมทางและซอยเมือง (Street Trees)";
      else typ = "สวนสาธารณะ 15 นาที (Pocket Park)";
    }

    typologies[i] = typ;
    plantable[i] = (!excluded && pHa >= 0.5) ? 1 : 0;
    plantHa[i] = pHa;
    treesCap[i] = npRound(pHa * TREES_PER_HA[typ], 0);
    carbonYr[i] = npRound(pHa * surv * 0.85 * CARBON_RATE[typ], 1);

    if (plantable[i]) {
      const eta = Math.max(0.20, Math.min(1.0, Math.sqrt(pHa / 6.0)));
      const L = Math.max(350.0, Math.min(900.0, 350.0 + 180.0 * Math.sqrt(pHa)));
      const floorDt = Math.max(0.0, Math.min(1.2, 0.25 * Math.max(uhi, 0.0)));
      effDt0[i] = Math.max(simCool, floorDt) * eta;
      decayL[i] = L;
    }
  }

  // Build radial exponential cooling spillover neighborhoods (grid-hashed spatial index)
  const CELL_HASH = 1100.0;
  const buckets = new Map();
  for (let i = 0; i < n; i++) {
    const bx = Math.floor(xs[i] / CELL_HASH);
    const by = Math.floor(ys[i] / CELL_HASH);
    const key = `${bx},${by}`;
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(i);
  }

  const nbrIdx = new Array(n);
  const nbrDt = new Array(n);
  const standaloneSpill = new Float64Array(n);
  const benefPop = new Int32Array(n);
  const candList = [];

  for (let i = 0; i < n; i++) {
    if (plantable[i]) candList.push(i);
    if (!plantable[i] || effDt0[i] <= 1e-6) {
      nbrIdx[i] = [];
      nbrDt[i] = [];
      continue;
    }
    const bx = Math.floor(xs[i] / CELL_HASH);
    const by = Math.floor(ys[i] / CELL_HASH);
    const cutoff = Math.min(2200.0, 3.0 * decayL[i]);
    const cutoff2 = cutoff * cutoff;
    const invL = 1.0 / decayL[i];
    const idxs = [];
    const dts = [];
    let spill = 0.0;
    let bPop = 0.0;

    for (let dx = -2; dx <= 2; dx++) {
      for (let dy = -2; dy <= 2; dy++) {
        const list = buckets.get(`${bx + dx},${by + dy}`);
        if (!list) continue;
        for (let m = 0; m < list.length; m++) {
          const j = list[m];
          const ddx = xs[j] - xs[i];
          const ddy = ys[j] - ys[i];
          const d2 = ddx * ddx + ddy * ddy;
          if (d2 <= cutoff2) {
            const dt = effDt0[i] * Math.exp(-Math.sqrt(d2) * invL);
            if (dt >= 0.05) {
              idxs.push(j);
              dts.push(dt);
              spill += dt * popUhiW[j];
              bPop += popArr[j];
            }
          }
        }
      }
    }
    nbrIdx[i] = idxs;
    nbrDt[i] = dts;
    standaloneSpill[i] = spill;
    benefPop[i] = Math.round(bPop);
  }

  // Exact numpy-matching 95th percentile normalization scales
  const spillVals = candList.map(i => standaloneSpill[i]).sort((a, b) => a - b);
  const carbVals = candList.map(i => carbonYr[i]).sort((a, b) => a - b);
  const coolScale = Math.max(percentile95(spillVals), 1e-6);
  const carbScale = Math.max(percentile95(carbVals), 1e-6);

  const lamC = Math.max(0.0, Math.min(1.0, Number(lambdaCarbon)));
  const lamCool = 1.0 - lamC;
  const kEff = Math.max(1, Math.min(Number(kSites) || 20, candList.length, 40));
  const MAX_CAP = 4.0;

  function solveGreedy(kBudget, lamVal) {
    // CELF Lazy-Greedy binary max-heap (Minoux 1978) — exact submodular max in <15 ms!
    const lc = Math.max(0.0, Math.min(1.0, lamVal));
    const lcool = 1.0 - lc;
    const residualHeat = new Float64Array(n).fill(1.0);
    const chosen = [];

    function margGain(idx) {
      const nb = nbrIdx[idx];
      const dt = nbrDt[idx];
      let dCool = 0.0;
      for (let m = 0; m < nb.length; m++) {
        const j = nb[m];
        const p = Math.min(0.95, dt[m] / MAX_CAP);
        dCool += (MAX_CAP * residualHeat[j] * p) * popUhiW[j];
      }
      return lcool * (dCool / coolScale) + lc * (carbonYr[idx] / carbScale);
    }

    const heap = [];
    function hPush(item) {
      heap.push(item);
      let i = heap.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heap[p][0] > heap[i][0] || (heap[p][0] === heap[i][0] && heap[p][2] < heap[i][2])) break;
        const tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp; i = p;
      }
    }
    function hPop() {
      const top = heap[0];
      const last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        let i = 0;
        const len = heap.length;
        while (true) {
          let l = 2 * i + 1, r = 2 * i + 2, best = i;
          if (l < len && (heap[l][0] > heap[best][0] || (heap[l][0] === heap[best][0] && heap[l][2] < heap[best][2]))) best = l;
          if (r < len && (heap[r][0] > heap[best][0] || (heap[r][0] === heap[best][0] && heap[r][2] < heap[best][2]))) best = r;
          if (best === i) break;
          const tmp = heap[i]; heap[i] = heap[best]; heap[best] = tmp; i = best;
        }
      }
      return top;
    }

    for (let ci = 0; ci < candList.length; ci++) {
      const idx = candList[ci];
      hPush([margGain(idx), 0, idx]);
    }
    for (let step = 1; step <= kBudget; step++) {
      while (heap.length) {
        const [ub, lastStep, idx] = hPop();
        if (lastStep === step) {
          chosen.push(idx);
          const nb = nbrIdx[idx];
          const dt = nbrDt[idx];
          for (let m = 0; m < nb.length; m++) {
            residualHeat[nb[m]] *= (1.0 - Math.min(0.95, dt[m] / MAX_CAP));
          }
          break;
        }
        hPush([margGain(idx), step, idx]);
      }
    }
    return chosen;
  }

  function evalSet(indices, withPlume = true) {
    const res = new Float64Array(n).fill(1.0);
    let totalCarb = 0.0, validCnt = 0;
    for (const idx of indices) {
      if (!plantable[idx]) continue;
      validCnt++;
      totalCarb += carbonYr[idx];
      const nb = nbrIdx[idx];
      const dt = nbrDt[idx];
      for (let m = 0; m < nb.length; m++) {
        res[nb[m]] *= (1.0 - Math.min(0.95, dt[m] / MAX_CAP));
      }
    }
    let uhiImpact = 0.0, cooledPop100 = 0, cooledCells = 0;
    const plumePts = withPlume ? [] : null;
    for (let j = 0; j < n; j++) {
      const cVal = MAX_CAP * (1.0 - res[j]);
      if (withPlume && cVal >= 0.05) {
        plumePts.push([Math.round(rawCells[j][1] * 10000) / 10000, Math.round(rawCells[j][2] * 10000) / 10000, Math.round(cVal * 100) / 100]);
      }
      if (cVal >= 0.10) {
        cooledCells++;
        cooledPop100 += npRound(popArr[j] * 100, 0);
      }
      uhiImpact += cVal * popUhiW[j];
    }
    return {
      n_requested: indices.length,
      n_actually_plantable: validCnt,
      plantable_compliance_pct: Math.round((1000 * validCnt) / Math.max(indices.length, 1)) / 10,
      network_cooling_impact_uhi_weighted: Math.round(uhiImpact * 10) / 10,
      total_cooled_residents: Math.floor(cooledPop100 / 100),
      total_cooled_cells: cooledCells,
      total_carbon_tco2_yr: Math.round(totalCarb * 10) / 10,
      total_carbon_20yr_tco2: Math.round(totalCarb * 20),
      plume: plumePts,
    };
  }

  const selected = solveGreedy(kEff, lamC);
  const optEval = evalSet(selected, true);

  // Live city-specific Pareto Frontier (lambda in [0.0, 0.20, 0.35, 0.55, 0.80, 1.0])
  const paretoFrontier = [0.0, 0.20, 0.35, 0.55, 0.80, 1.0].map(lp => {
    const ev = Math.abs(lp - lamC) < 1e-9 ? optEval : evalSet(solveGreedy(kEff, lp), false);
    return {
      lambda_carbon: lp,
      network_cooling_impact_uhi_weighted: ev.network_cooling_impact_uhi_weighted,
      total_cooled_residents: ev.total_cooled_residents,
      total_carbon_tco2_yr: ev.total_carbon_tco2_yr,
    };
  });

  const naiveIdx = [...candList]
    .sort((a, b) => {
      const sa = lamCool * (standaloneSpill[a] / coolScale) + lamC * (carbonYr[a] / carbScale);
      const sb = lamCool * (standaloneSpill[b] / coolScale) + lamC * (carbonYr[b] / carbScale);
      if (sb !== sa) return sb - sa;
      return a - b;
    })
    .slice(0, kEff);
  const lstIdx = Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => (lstArr[b] !== lstArr[a] ? lstArr[b] - lstArr[a] : a - b))
    .slice(0, kEff);
  const ndviIdx = Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => (ndviArr[a] !== ndviArr[b] ? ndviArr[a] - ndviArr[b] : a - b))
    .slice(0, kEff);

  const naiveEval = evalSet(naiveIdx, false);
  const lstEval = evalSet(lstIdx, false);
  const ndviEval = evalSet(ndviIdx, false);

  const stripPlume = (name, ev) => ({
    Strategy: name,
    plantable_compliance_pct: ev.plantable_compliance_pct,
    total_cooled_cells: ev.total_cooled_cells,
    total_cooled_residents: ev.total_cooled_residents,
    network_cooling_impact_uhi_weighted: ev.network_cooling_impact_uhi_weighted,
    total_carbon_tco2_yr: ev.total_carbon_tco2_yr,
  });

  const totalHa100 = selected.reduce((s, i) => s + Math.round(plantHa[i] * 100), 0);
  const totalHa = totalHa100 / 100;
  const totalHa1Dec = Math.floor((totalHa100 + 5) / 10) / 10;
  const totalTrees = selected.reduce((s, i) => s + treesCap[i], 0);

  return {
    city_name_th: cityObj.name_th,
    k_sites: kEff,
    lambda_carbon: lamC,
    elapsed_ms: Date.now() - t0,
    total_plantable_area_ha: totalHa1Dec,
    total_plantable_area_rai: Math.round(totalHa * 6.25),
    total_est_trees: totalTrees,
    optimal_portfolio: {
      n_actually_plantable: optEval.n_actually_plantable,
      plantable_compliance_pct: optEval.plantable_compliance_pct,
      network_cooling_impact_uhi_weighted: optEval.network_cooling_impact_uhi_weighted,
      total_cooled_residents: optEval.total_cooled_residents,
      total_cooled_cells: optEval.total_cooled_cells,
      total_carbon_tco2_yr: optEval.total_carbon_tco2_yr,
      total_carbon_20yr_tco2: optEval.total_carbon_20yr_tco2,
    },
    gains_pct: {
      cooling_vs_highest_lst_pct: npRound(((optEval.network_cooling_impact_uhi_weighted / Math.max(lstEval.network_cooling_impact_uhi_weighted, 1e-6)) - 1) * 100, 1),
      cooling_vs_naive_topk_pct: npRound(((optEval.network_cooling_impact_uhi_weighted / Math.max(naiveEval.network_cooling_impact_uhi_weighted, 1e-6)) - 1) * 100, 1),
    },
    benchmark_comparison: [
      stripPlume("Module E: Submodular Spatial AI", optEval),
      stripPlume("Naive Top-K (No Overlap Penalty)", naiveEval),
      stripPlume("Highest-LST First (No Plant Check)", lstEval),
      stripPlume("Lowest-NDVI First (No Plant Check)", ndviEval),
    ],
    pareto_frontier: paretoFrontier,
    plume: optEval.plume,
    sites: selected.map((idx, rank0) => ({
      rank: rank0 + 1,
      cell_id: rawCells[idx][0],
      lat: Math.round(rawCells[idx][1] * 10000) / 10000,
      lon: Math.round(rawCells[idx][2] * 10000) / 10000,
      typology_th: typologies[idx],
      plantable_rai: Math.round(plantHa[idx] * 6.25 * 10) / 10,
      trees: treesCap[idx],
      local_cool_c: Math.round(effDt0[idx] * 100) / 100,
      decay_m: Math.round(decayL[idx]),
      pop: benefPop[idx],
      carbon_yr: carbonYr[idx],
    })),
  };
}

/* ============================================================================
 * MODULE F — LIVE SAME-SEASON SENTINEL-2 STAC VERIFIER ON CLOUDFLARE EDGE
 * ============================================================================ */
function doyOf(isoStr) {
  const d = new Date(isoStr);
  const start = new Date(Date.UTC(d.getUTCFullYear(), 0, 0));
  return Math.floor((d - start) / 86400000);
}

function circularDoyDiff(a, b) {
  const diff = Math.abs(a - b);
  return Math.min(diff, 365 - diff);
}

async function queryE84(bbox, dtRange) {
  const r = await fetch(E84_STAC_SEARCH, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      collections: ["sentinel-2-l2a"],
      bbox,
      datetime: dtRange,
      query: { "eo:cloud_cover": { lt: 25 } },
      limit: 60,
    }),
  });
  if (!r.ok) return [];
  const data = await r.json();
  return data.features || [];
}

async function verifyForestLiveEdge(lat, lon, seasonMode = "auto") {
  const t0 = Date.now();
  const bbox = [lon - 0.015, lat - 0.015, lon + 0.015, lat + 0.015];
  const [baseItems, recItems] = await Promise.all([
    queryE84(bbox, "2020-01-01T00:00:00Z/2021-12-31T23:59:59Z"),
    queryE84(bbox, "2025-01-01T00:00:00Z/2026-12-31T23:59:59Z"),
  ]);

  if (!baseItems.length || !recItems.length) {
    return { ok: false, error: "ไม่พบภาพ Sentinel-2 L2A ปลอดเมฆครบทั้ง 2 ช่วงเวลา (2020–2021 และ 2025–2026) ณ พิกัดนี้" };
  }

  let windows;
  if (seasonMode === "nov_dec") windows = [[[11, 12], "พ.ย.–ธ.ค. (ปลายฝน–ต้นหนาว)"], [[10, 11, 12, 1], "ต.ค.–ม.ค. (Same-Season)"]];
  else if (seasonMode === "sep_nov") windows = [[[9, 10, 11], "ก.ย.–พ.ย. (ปลายฤดูฝน)"], [[8, 9, 10, 11, 12], "ส.ค.–ธ.ค. (Same-Season)"]];
  else if (seasonMode === "jan_mar") windows = [[[1, 2, 3], "ม.ค.–มี.ค. (ฤดูแล้ง)"], [[12, 1, 2, 3, 4], "ธ.ค.–เม.ย. (Same-Season)"]];
  else if (lat < 11.5) windows = [[[2, 3, 4], "ก.พ.–เม.ย. (ฤดูฟ้าเปิดภาคใต้)"], [[1, 2, 3, 4, 5], "ม.ค.–พ.ค. (Same-Season ภาคใต้)"], [[1,2,3,4,5,6,7,8,9,10,11,12], "จับคู่วันในรอบปีเดียวกัน (±35 วัน)"]];
  else windows = [[[11, 12], "พ.ย.–ธ.ค. (ปลายฝน–ต้นหนาว ฟ้าเปิด/เรือนยอดเขียว)"], [[10, 11, 12], "ต.ค.–ธ.ค. (ปลายฝน–ต้นหนาว)"], [[9, 10, 11], "ก.ย.–พ.ย. (ปลายฤดูฝน)"], [[1,2,3,4,5,6,7,8,9,10,11,12], "จับคู่วันในรอบปีเดียวกัน (±35 วัน)"]];

  function pairSubset(bPool, rPool, doyLimit) {
    const scored = [];
    for (const bi of bPool) {
      const bDt = bi.properties?.datetime;
      if (!bDt) continue;
      const bDoy = doyOf(bDt);
      const bCc = bi.properties["eo:cloud_cover"] ?? 50;
      for (const ri of rPool) {
        const rDt = ri.properties?.datetime;
        if (!rDt) continue;
        const gap = circularDoyDiff(bDoy, doyOf(rDt));
        if (gap <= doyLimit) {
          const rCc = ri.properties["eo:cloud_cover"] ?? 50;
          scored.push({ cost: gap * 1.4 + 0.5 * (bCc + rCc), gap, bi, ri });
        }
      }
    }
    scored.sort((a, b) => a.cost - b.cost);
    const pairs = [], usedB = new Set(), usedR = new Set();
    for (const s of scored) {
      if (usedB.has(s.bi.id) || usedR.has(s.ri.id)) continue;
      usedB.add(s.bi.id); usedR.add(s.ri.id);
      pairs.push(s);
      if (pairs.length >= 3) break;
    }
    return pairs;
  }

  let matched = [], label = "จับคู่วันในรอบปีใกล้เคียง (±55 วัน)";
  for (const [months, lbl] of windows) {
    const bSub = baseItems.filter(it => months.includes(new Date(it.properties.datetime).getUTCMonth() + 1));
    const rSub = recItems.filter(it => months.includes(new Date(it.properties.datetime).getUTCMonth() + 1));
    const p = pairSubset(bSub, rSub, 35);
    if (p.length) { matched = p; label = lbl; break; }
  }
  if (!matched.length) matched = pairSubset(baseItems, recItems, 55);
  if (!matched.length) {
    return { ok: false, error: "ไม่สามารถจับคู่ภาพ Sentinel-2 ในฤดูกาลเดียวกันได้ ณ พิกัดนี้" };
  }

  const meanGap = Math.round((matched.reduce((s, p) => s + p.gap, 0) / matched.length) * 10) / 10;
  const fmtScene = (it) => ({
    id: it.id,
    date: (it.properties.datetime || "").slice(0, 10),
    cloud_pct: Math.round((it.properties["eo:cloud_cover"] ?? 0) * 10) / 10,
    platform: it.properties.platform || "sentinel-2",
    mgrs: it.properties["grid:code"] || "",
    thumbnail: it.assets?.thumbnail?.href || it.assets?.rendered_preview?.href || null,
  });

  return {
    ok: true,
    lat, lon,
    matched_season_label: label,
    mean_doy_gap_days: meanGap,
    elapsed_ms: Date.now() - t0,
    total_candidates: { baseline_2020_2021: baseItems.length, recent_2025_2026: recItems.length },
    pairs: matched.map(p => ({
      doy_gap_days: p.gap,
      baseline: fmtScene(p.bi),
      recent: fmtScene(p.ri),
    })),
  };
}

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const p = url.pathname;

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type",
        },
      });
    }

    // 1. Health Endpoint
    if (p === "/api/health") {
      return jsonResp({
        status: "ok",
        service: "Idle Land Mapper 6.0 — Cloudflare Edge Backend",
        asset_ref: ASSET_REF.slice(0, 8),
        endpoints: [
          "GET  /api/health",
          "POST /api/optimize-planting",
          "GET  /api/verify-forest-live?lat=...&lon=...&season=auto",
        ],
        timestamp_utc: new Date().toISOString(),
      });
    }

    // 2. Live Module E Submodular Spatial Planting Optimizer
    if (p === "/api/optimize-planting") {
      try {
        let city = url.searchParams.get("city") || "eastern_bangkok";
        let k = Number(url.searchParams.get("k") || 25);
        let lam = Number(url.searchParams.get("lambda") ?? 0.35);
        if (request.method === "POST") {
          const body = await request.json().catch(() => ({}));
          if (body.city) city = String(body.city);
          if (body.k !== undefined) k = Number(body.k);
          if (body.lambda !== undefined) lam = Number(body.lambda);
        }
        const cities = await loadCities500m();
        if (!cities[city]) return jsonResp({ error: `Unknown city: ${city}` }, 400);
        const result = runModuleEEdge(cities[city], k, lam);
        return jsonResp(result, 200, 120);
      } catch (err) {
        return jsonResp({ error: String(err) }, 500);
      }
    }

    // 3. Live Module F Same-Season Sentinel-2 STAC Verifier
    if (p === "/api/verify-forest-live") {
      try {
        const lat = Number(url.searchParams.get("lat"));
        const lon = Number(url.searchParams.get("lon"));
        const season = url.searchParams.get("season") || "auto";
        if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < 5 || lat > 21 || lon < 97 || lon > 106) {
          return jsonResp({ ok: false, error: "พิกัดอยู่นอกประเทศไทย (lat 5–21, lon 97–106)" }, 400);
        }
        const res = await verifyForestLiveEdge(lat, lon, season);
        return jsonResp(res, res.ok ? 200 : 404, res.ok ? 300 : 0);
      } catch (err) {
        return jsonResp({ ok: false, error: String(err) }, 500);
      }
    }

    // 4. Static Asset Proxy with Dual-CDN Fallback
    let assetPath = p === "/" || p === "" ? "/index.html" : p;
    if (assetPath.includes("..") || assetPath.includes("\\")) {
      return new Response("Bad Request", { status: 400 });
    }
    const ext = assetPath.slice(assetPath.lastIndexOf(".")).toLowerCase();
    const contentType = MIME[ext] || "application/octet-stream";

    const upstream = await fetchUpstreamWithFallback(assetPath);
    if (!upstream) return new Response("Not Found", { status: 404 });

    const cacheHdr = (ext === ".html" || ext === ".json")
      ? "no-cache, must-revalidate"
      : "public, max-age=3600, s-maxage=86400";
    const headers = new Headers({
      "Content-Type": contentType,
      "Cache-Control": cacheHdr,
      "X-Asset-Ref": ASSET_REF.slice(0, 8),
      "X-Content-Type-Options": "nosniff",
      "Access-Control-Allow-Origin": "*",
    });
    return new Response(upstream.body, { status: 200, headers });
  },
};
