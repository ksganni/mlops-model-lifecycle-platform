"""Generate sample datasets for training and drift checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings, project_path
from src.data import save_datasets


def main() -> None:
    settings = load_settings()
    counts = save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
    )
    print("Data generated:")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
