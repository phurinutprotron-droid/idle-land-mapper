# Reproducibility Guide — Idle Land Mapper 6.0 (All-Thailand)

## Verified Software Environment
- **OS:** `Windows 11` | **Python:** `3.14.4`
- **scikit-learn:** `1.9.1` | **pandas:** `3.1.2`
- **Package Manager:** `uv` (`pyproject.toml` + `uv.lock`) | **Seeds:** `2027`, `42`

## Exact End-to-End Reproduction Commands
```powershell
cd idle-land-mapper

# 1. Install dependencies (standard pip OR uv)
pip install -r requirements.txt
# or: uv sync

# 2. Verify all 14 unit & scientific integrity tests (v5.3 + v6.0 + All-Thailand + Modules E-F)
python -m unittest discover -s tests -v

# 3. (Optional) Re-run national / 500m / Module E / Module F pipelines from cached real observations
python scripts/predict_thailand_national.py --from-cache
python scripts/predict_grid_500m.py --from-cache
python scripts/run_planting_optimizer.py
python scripts/detect_forest_encroachment_thailand.py --from-cache
python scripts/run_v6_pipeline.py

# 4. (Optional) Regenerate all 7 300-DPI Figures & all 15 Competition Deliverables
python scripts/generate_v6_figures.py
python scripts/generate_v6_deliverables.py

# 5. Launch the Swiss-Editorial Geospatial Research Dashboard
streamlit run app.py
```
