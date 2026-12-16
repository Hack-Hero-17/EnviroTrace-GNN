# ENVIROTRACE-GNN - Tier 1 pipeline, end to end.
# Everything below runs on CPU. Step 1 is the slow one (~4 min of MCS mapping).

$ErrorActionPreference = "Stop"
$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

Write-Host "`n[1/3] Module I  - mine reverse templates from confirmed reactions" -ForegroundColor Cyan
& $py scripts/10_build_tier1_corpus.py

Write-Host "`n[2/3] Module II - train the retro-search policy, score top-k parent recovery" -ForegroundColor Cyan
& $py scripts/11_train_tier1.py --epochs 180

Write-Host "`n[3/3] Module IV - joint profile inference vs per-product inference" -ForegroundColor Cyan
& $py scripts/12_profile_attribution_tier1.py

Write-Host "`nReports in artifacts/reports/tier1_*.json" -ForegroundColor Green
