$ErrorActionPreference = "Stop"
.\.venv\Scripts\Activate.ps1
python scripts\download_data.py --output data\raw\elliptic
python scripts\run_all.py --mode real --data-dir data\raw\elliptic --epochs 18
python scripts\show_scores.py
Write-Host "Real-data run complete. Read reports\results\model_comparison.json"
