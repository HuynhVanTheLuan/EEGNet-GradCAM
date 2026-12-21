import csv
import json
from pathlib import Path
import unittest

import yaml

from src.preprocessing.split_validation import validate_splits

ROOT = Path(__file__).resolve().parents[1]


class PatientSplitTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
        self.manifest = json.loads((ROOT / "configs/splits/outer_inner_folds.json").read_text())
        with (ROOT / "configs/splits/fold_assignments.csv").open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))

    def test_valid_manifest(self):
        validate_splits(self.manifest, self.config, self.rows)

    def test_overlap_rejected(self):
        self.manifest["fold_design"]["folds"][0]["validation"][0] = "P02"
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_splits(self.manifest, self.config, self.rows)

    def test_duplicate_group_rejected(self):
        self.manifest["fold_design"]["folds"][0]["train"][1] = "P02"
        with self.assertRaisesRegex(ValueError, "count"):
            validate_splits(self.manifest, self.config, self.rows)

    def test_repeated_outer_test_rejected(self):
        first, second = self.manifest["fold_design"]["folds"][:2]
        second["train"], second["outer_test"] = (
            ["P05", "P03", "P04"], ["P01", "P02"]
        )
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_splits(self.manifest, self.config, self.rows)

    def test_csv_mismatch_rejected(self):
        self.rows[0]["role"] = "validation"
        with self.assertRaisesRegex(ValueError, "CSV"):
            validate_splits(self.manifest, self.config, self.rows)
