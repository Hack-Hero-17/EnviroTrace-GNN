# Full proof-of-concept run.  Activate the venv first:
#   .\.venv\Scripts\Activate.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python scripts/01_mine_rules.py
python scripts/02_build_dataset.py
python scripts/03_train_gnn.py --epochs 60
python scripts/04_demo_attribution.py --scenario textile_district
python scripts/04_demo_attribution.py --scenario metal_finishing_estate
python scripts/04_demo_attribution.py --scenario municipal_wwtp

Write-Host ""
Write-Host "artifacts/ holds the trained model, JSON reports and figures." -ForegroundColor Green
