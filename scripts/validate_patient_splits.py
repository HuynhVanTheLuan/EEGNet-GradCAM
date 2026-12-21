"""Validate patient-level splits without loading EEG recordings."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.split_validation import load_and_validate
from src.preprocessing.chbmit_summary import CHBMIT_PATIENT_TO_GROUP


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/splits/outer_inner_folds.json")
    parser.add_argument("--assignments", type=Path, default=ROOT / "configs/splits/fold_assignments.csv")
    parser.add_argument("--inventory", type=Path, help="Optional local CHB-MIT recording inventory")
    args = parser.parse_args()
    try:
        load_and_validate(args.config, args.manifest, args.assignments)
        if args.inventory:
            with args.inventory.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ValueError("Recording inventory is empty")
            seen_paths = set()
            groups = set()
            for row in rows:
                group = CHBMIT_PATIENT_TO_GROUP.get(row["patient_id"])
                if group is None or group != row["group_id"]:
                    raise ValueError("Recording inventory has inconsistent patient grouping")
                if row["relative_path"] in seen_paths:
                    raise ValueError("Recording inventory has duplicate entries")
                seen_paths.add(row["relative_path"])
                groups.add(group)
            import json
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if groups != set(manifest["patient_groups"]):
                raise ValueError("Recording inventory groups differ from split manifest")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Split validation failed: {exc}\n")
    print("Patient splits validated: roles disjoint, manifests consistent, each group tested once.")


if __name__ == "__main__":
    main()
