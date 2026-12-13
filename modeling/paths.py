"""Artifact paths for standalone commands and isolated Airflow runs."""

import os
from pathlib import Path

REPORTS = Path(os.environ.get("LOAN_REPORTS_DIR", "reports"))
