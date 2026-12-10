"""Generate the Bangkok & Vicinity 18 High-Risk 5x5 km Pilot Field Validation CSV with direct map links."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    src = ROOT / "data" / "thailand_5x5km_real_grid.csv"
    df = pd.read_csv(src)

    bkk_high = (
        df[(df["region"] == "กรุงเทพฯ และปริมณฑล") & (df["fringe_risk_score"] >= 70.0)]
        .sort_values(["fringe_risk_score", "built_pct"], ascending=False)
        .reset_index(drop=True)
    )

    bkk_high["priority_rank"] = range(1, len(bkk_high) + 1)
    bkk_high["google_maps_url"] = bkk_high.apply(
        lambda r: f"https://www.google.com/maps/@{r['lat']},{r['lon']},15z/data=!3m1!1e3", axis=1
    )
    bkk_high["google_earth_url"] = bkk_high.apply(
        lambda r: f"https://earth.google.com/web/@{r['lat']},{r['lon']},1200a,2500d,35y,0h,0t,0r", axis=1
    )

    # Blank field-verification columns for officers / researchers to fill during audit
    for col in [
        "inspector_id",
        "inspection_date",
        "field_verified_class",        # active_agriculture | short_term_fallow | idle_abandoned | suspected_tax_farming | built_up
        "crop_species_observed",       # e.g., กล้วยน้ำว้า, มะนาว, นาข้าว, วัชพืช
        "planted_in_ground_or_pot",    # in_ground | pot_or_bag | none
        "has_irrigation_or_care",      # yes | no | unclear
        "est_density_meets_annex3",    # yes | no | na
        "est_cultivated_pct",          # 0-100
        "photo_evidence_ref",
        "field_notes",
    ]:
        bkk_high[col] = ""

    cols = [
        "priority_rank",
        "cell_id",
        "region",
        "lat",
        "lon",
        "fringe_risk_score",
        "built_pct",
        "crop_pct",
        "grass_idle_pct",
        "google_maps_url",
        "google_earth_url",
        "inspector_id",
        "inspection_date",
        "field_verified_class",
        "crop_species_observed",
        "planted_in_ground_or_pot",
        "has_irrigation_or_care",
        "est_density_meets_annex3",
        "est_cultivated_pct",
        "photo_evidence_ref",
        "field_notes",
    ]

    out_csv = ROOT / "data" / "pilot_bkk_18_field_validation.csv"
    bkk_high[cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Generated {len(bkk_high)} Bangkok & Vicinity high-risk field validation rows -> {out_csv}")
    print(bkk_high[["priority_rank", "cell_id", "lat", "lon", "built_pct", "crop_pct", "grass_idle_pct", "fringe_risk_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
