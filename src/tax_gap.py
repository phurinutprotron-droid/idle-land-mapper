"""Thai Land and Building Tax Act B.E. 2562 (2019) calculator for Tax-Gap estimation.

Section 40 (มาตรา 40) compliance:
- For individual owners (บุคคลธรรมดา), the 50M THB agricultural exemption applies ONCE
  to the AGGREGATED value of all agricultural land/buildings owned by the same person
  within the SAME Local Administrative Organization (อปท.), NOT separately per parcel.
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from .config import SQW_PER_RAI


AGRI_BRACKETS: Tuple[Tuple[float, float], ...] = (
    (75_000_000.0, 0.0001),
    (25_000_000.0, 0.0003),   # 75M - 100M
    (400_000_000.0, 0.0005),  # 100M - 500M
    (500_000_000.0, 0.0007),  # 500M - 1,000M
    (float("inf"), 0.0010),   # > 1,000M
)

IDLE_BASE_BRACKETS: Tuple[Tuple[float, float], ...] = (
    (50_000_000.0, 0.003),
    (150_000_000.0, 0.004),   # 50M - 200M
    (800_000_000.0, 0.005),   # 200M - 1,000M
    (4_000_000_000.0, 0.006), # 1,000M - 5,000M
    (float("inf"), 0.007),    # > 5,000M
)


def _apply_brackets(value: float, brackets: Tuple[Tuple[float, float], ...]) -> float:
    remaining = max(0.0, value)
    tax = 0.0
    for limit, rate in brackets:
        if remaining <= 0:
            break
        chunk = min(remaining, limit)
        tax += chunk * rate
        remaining -= chunk
    return round(tax, 2)


def calc_agriculture_tax_thb(assessed_value_thb: float, is_individual: bool = True) -> float:
    """Calculate annual agricultural tax for a SINGLE total tax base (already aggregated per owner & อปท.)."""
    taxable = max(0.0, assessed_value_thb - 50_000_000.0) if is_individual else assessed_value_thb
    return _apply_brackets(taxable, AGRI_BRACKETS)


def calc_owner_agriculture_tax_section40(
    parcel_values_thb: List[float], is_individual: bool = True
) -> Tuple[float, List[float]]:
    """Calculate Section 40 aggregated agricultural tax for one owner within one อปท.

    Example: Two parcels of 30M THB each (total 60M THB) for an individual owner:
    - Combined base = 60M -> minus 50M exemption once -> 10M taxable * 0.01% = 1,000 THB total
      (500 THB allocated to each parcel).
    """
    vals = [max(0.0, float(v)) for v in parcel_values_thb]
    total_val = sum(vals)
    if total_val <= 0:
        return 0.0, [0.0 for _ in vals]

    total_tax = calc_agriculture_tax_thb(total_val, is_individual=is_individual)
    allocated = [round(total_tax * (v / total_val), 2) for v in vals]
    return total_tax, allocated


def calc_idle_land_tax_thb(assessed_value_thb: float, consecutive_idle_years: int = 3) -> float:
    """Calculate annual land tax for idle/unused land including the +0.3% per 3-year penalty (cap 3.0%)."""
    if assessed_value_thb <= 0:
        return 0.0

    penalty_steps = max(0, (consecutive_idle_years - 1) // 3)
    penalty_rate = 0.003 * penalty_steps
    adjusted = tuple((limit, min(0.03, rate + penalty_rate)) for limit, rate in IDLE_BASE_BRACKETS)
    return _apply_brackets(assessed_value_thb, adjusted)


def annotate_tax_gap(
    df: pd.DataFrame,
    pred_col: str = "predicted_class",
    owner_col: Optional[str] = None,
    lao_col: str = "district_code",
    is_individual: bool = True,
) -> pd.DataFrame:
    """Add assessed value, agri tax (Section 40 if owner_col given, else full-base + per-parcel note), and tax gap.

    When `owner_col` is None (anonymized/satellite data without owner IDs), we compute `agri_tax_thb`
    using the full base (without assuming a separate 50M exemption per parcel) so multi-parcel owners
    are not under-taxed, and store `tax_basis_note` explicitly.
    """
    out = df.copy()
    out["assessed_value_thb"] = np.maximum(0.0, out["area_rai"].astype(float) * SQW_PER_RAI * out["est_price_per_sqw"].astype(float))

    if owner_col and owner_col in out.columns and lao_col in out.columns:
        valid_mask = (
            out[owner_col].notna()
            & out[lao_col].notna()
            & (out[owner_col].astype(str).str.strip() != "")
            & (out[lao_col].astype(str).str.strip() != "")
        )
        agri_tax_series = pd.Series(np.nan, index=out.index, dtype=float)
        basis_notes = pd.Series("", index=out.index, dtype=object)

        # Exact Section 40 aggregation for rows with complete (owner, local authority)
        for (_, _), grp in out[valid_mask].groupby([owner_col, lao_col], sort=False):
            _, alloc = calc_owner_agriculture_tax_section40(
                grp["assessed_value_thb"].tolist(), is_individual=is_individual
            )
            agri_tax_series.loc[grp.index] = alloc
            basis_notes.loc[grp.index] = "มาตรา 40 รวมฐานรายเจ้าของต่อ อปท."

        # Missing owner or อปท. -> cannot determine Section 40 exemption; use full-base agricultural tax & flag clearly
        invalid_idx = out.index[~valid_mask]
        if len(invalid_idx) > 0:
            agri_tax_series.loc[invalid_idx] = [
                calc_agriculture_tax_thb(float(v), is_individual=False)
                for v in out.loc[invalid_idx, "assessed_value_thb"]
            ]
            basis_notes.loc[invalid_idx] = "ข้อมูลเจ้าของ/อปท. ไม่ครบ — ไม่สามารถคำนวณสิทธิยกเว้นมาตรา 40 (ใช้ฐานเต็ม)"

        out["agri_tax_thb"] = agri_tax_series.round(2)
        out["tax_basis_note"] = basis_notes
    else:
        # Without owner IDs (PDPA), use conservative full-base agricultural rate (0.01%–0.10%, no per-parcel 50M deduction)
        out["agri_tax_thb"] = [
            calc_agriculture_tax_thb(float(v), is_individual=False) for v in out["assessed_value_thb"]
        ]
        out["tax_basis_note"] = "ประเมินฐานเต็ม (ไม่หักยกเว้น 50 ลบ./แปลง เพราะไม่มีรหัสเจ้าของตามมาตรา 40)"

    idle_taxes = []
    tax_gaps = []
    for _, row in out.iterrows():
        val = float(row["assessed_value_thb"])
        idle_yrs = int(row.get("est_idle_years", 4))
        idle_tax = calc_idle_land_tax_thb(val, consecutive_idle_years=idle_yrs)
        gap = max(0.0, idle_tax - float(row["agri_tax_thb"])) if row[pred_col] in ("idle_abandoned", "suspected_tax_farming") else 0.0
        idle_taxes.append(idle_tax)
        tax_gaps.append(round(gap, 2))

    out["idle_tax_thb"] = idle_taxes
    out["est_tax_gap_thb"] = tax_gaps
    return out
