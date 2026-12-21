"""Validate patient-grouped cross-validation manifests before windowing."""

from collections import Counter
import csv
import json
from pathlib import Path

import yaml

ROLES = ("train", "validation", "outer_test")


def validate_splits(manifest: dict, config: dict, rows: list[dict]) -> None:
    """Raise ValueError if the locked split design is inconsistent."""
    groups = set(manifest["patient_groups"])
    data = config["data"]
    validation = config["validation"]
    folds = manifest["fold_design"]["folds"]
    if len(groups) != data["selected_patients"] or len(folds) != validation["n_splits"]:
        raise ValueError("Patient or fold count differs from configuration")
    expected_counts = {
        "train": validation["train_groups_per_fold"],
        "validation": validation["validation_groups_per_fold"],
        "outer_test": validation["outer_test_groups_per_fold"],
    }
    fold_ids = set()
    expected_rows = set()
    test_counts = Counter()
    for fold in folds:
        fold_id = fold["fold_id"]
        if fold_id in fold_ids:
            raise ValueError("Duplicate fold ID")
        fold_ids.add(fold_id)
        if not fold.get("outer_test_locked"):
            raise ValueError(f"{fold_id}: test split must be locked")
        seen = set()
        for role in ROLES:
            members = fold[role]
            unique = set(members)
            if len(members) != expected_counts[role] or len(unique) != len(members):
                raise ValueError(f"{fold_id}: invalid {role} group count")
            if seen & unique:
                raise ValueError(f"{fold_id}: patient overlap across roles")
            if not unique <= groups:
                raise ValueError(f"{fold_id}: unknown patient group")
            seen.update(unique)
            expected_rows.update((fold_id, group, role) for group in unique)
            if role == "outer_test":
                test_counts.update(unique)
        if seen != groups:
            raise ValueError(f"{fold_id}: missing patient groups")
    if any(test_counts[group] != 1 for group in groups):
        raise ValueError("Each patient group must appear in outer test exactly once")
    actual_rows = [(r["fold_id"], r["group_id"], r["role"]) for r in rows]
    if len(actual_rows) != len(set(actual_rows)) or set(actual_rows) != expected_rows:
        raise ValueError("CSV assignments differ from JSON manifest")
    for row in rows:
        stats = manifest["patient_groups"][row["group_id"]]
        if (int(row["seizure_events"]) != stats["seizure_events"]
                or abs(float(row["duration_hours"]) - stats["duration_hours"]) > 0.001):
            raise ValueError("CSV patient statistics differ from JSON manifest")


def load_and_validate(config_path: Path, manifest_path: Path, csv_path: Path) -> None:
    """Read the project configuration and validate both assignment formats."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    validate_splits(manifest, config, rows)
