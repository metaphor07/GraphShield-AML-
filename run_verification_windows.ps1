$ErrorActionPreference = "Stop"
.\.venv\Scripts\Activate.ps1
python scripts\run_all.py --mode synthetic --nodes 6000 --epochs 18
pytest -q
python scripts\verify_api.py
python scripts\replay.py
python scripts\run_monitoring.py
python scripts\show_scores.py
Write-Host "Verification complete. Read reports\VERIFICATION_REPORT.md"
