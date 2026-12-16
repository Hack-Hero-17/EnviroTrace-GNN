"""Put ``src`` on sys.path so the scripts run without installing the package."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "artifacts" / "figures"
REPORTS = ROOT / "artifacts" / "reports"

for d in (PROCESSED, ARTIFACTS, FIGURES, REPORTS):
    d.mkdir(parents=True, exist_ok=True)
