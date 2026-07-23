"""CLI helper for scheduled drift checks + retraining."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrain import check_and_retrain


def main() -> None:
    force = "--force" in sys.argv
    result = check_and_retrain(force=force)
    print(json.dumps(result, indent=2))
    if result["drift_summary"]["drift_detected"]:
        sys.exit(2 if not result["retrained"] else 0)


if __name__ == "__main__":
    main()
