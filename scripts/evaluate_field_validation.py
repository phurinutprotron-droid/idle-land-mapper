"""Evaluate field-verified Precision & Hit-Rate after inspectors complete `pilot_bkk_18_field_validation.csv`.

Usage:
    uv run python scripts/evaluate_field_validation.py --csv data/pilot_bkk_18_field_validation.csv
"""

import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VALID_CLASSES = {"active_agriculture", "short_term_fallow", "idle_abandoned", "suspected_tax_farming", "built_up"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute real field-verified precision from completed inspection sheet.")
    parser.add_argument("--csv", default="data/pilot_bkk_18_field_validation.csv")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / args.csv)
    filled = df[df["field_verified_class"].notna() & (df["field_verified_class"].astype(str).str.strip() != "")].copy()
    if filled.empty:
        print("ยังไม่มีแถวที่กรอกผลตรวจภาคสนาม (field_verified_class ว่างทั้งหมด)")
        print("กรุณากรอกคอลัมน์ field_verified_class ด้วยค่า: active_agriculture, short_term_fallow, idle_abandoned, suspected_tax_farming, built_up")
        return

    filled["field_verified_class"] = filled["field_verified_class"].astype(str).str.strip()
    invalid = set(filled["field_verified_class"]) - VALID_CLASSES
    if invalid:
        raise ValueError(f"พบค่า field_verified_class ไม่ถูกต้อง: {invalid}")

    n = len(filled)
    n_sham = int((filled["field_verified_class"] == "suspected_tax_farming").sum())
    n_idle = int((filled["field_verified_class"] == "idle_abandoned").sum())
    n_actionable = n_sham + n_idle
    n_false_alarm = int(filled["field_verified_class"].isin(["active_agriculture", "short_term_fallow"]).sum())

    print(f"=== FIELD VALIDATION SUMMARY ({n}/{len(df)} cells inspected) ===")
    print(filled["field_verified_class"].value_counts().to_string())
    print(f"\nActionable Hit-Rate (Idle + Suspected Sham) : {n_actionable}/{n} ({n_actionable / n:.1%})")
    print(f"Suspected Sham Agriculture Rate             : {n_sham}/{n} ({n_sham / n:.1%})")
    print(f"False-Alarm Rate (Real Farm / Fallow)       : {n_false_alarm}/{n} ({n_false_alarm / n:.1%})")


if __name__ == "__main__":
    main()
