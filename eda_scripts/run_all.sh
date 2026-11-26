#!/usr/bin/env bash
# Re-run the full EDA pipeline from the project root. Logs -> eda_outputs/logs/, tables/figures -> eda_outputs/
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p eda_outputs/logs
for s in 01_audit 02_deep_dive_id_missing 02_deep_dive_tenure_equipment 02_deep_dive_usage_dynamics \
         02_deep_dive_billing_plan 02_deep_dive_quality_care 02_deep_dive_segments 02_deep_dive_robustness \
         02_deep_dive_signal_check 03_model_comparison 04_targeting_policy \
         05_roi_simulation 05b_roi_conditional_offer; do
  echo ">> $s"; $PY eda_scripts/$s.py 2>&1 | grep -v Warning > eda_outputs/logs/$s.log
done
echo ">> 99_independent_check"; $PY eda_scripts/99_independent_check.py telecom 2>&1 | grep -v Warning > eda_outputs/logs/99_independent_check.log
