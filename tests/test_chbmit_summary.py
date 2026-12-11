import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.preprocessing.chbmit_summary import (
    SeizureRecord,
    build_chbmit_tables,
    load_base_config,
    parse_chbmit_summary,
    plot_seizure_verification,
    select_seizures_for_verification,
)


class ChbmitSummaryTests(unittest.TestCase):
    def test_parse_handles_midnight_wrap_and_exclusion_rules(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            chb01_dir = root / "chb01"
            chb01_dir.mkdir()
            (chb01_dir / "chb01-summary.txt").write_text(
                "\n".join(
                    [
                        "Data Sampling Rate: 256 Hz",
                        "*************************",
                        "",
                        "Channels in EDF Files:",
                        "**********************",
                        "Channel 1: FP1-F7",
                        "Channel 2: F7-T7",
                        "Channel 3: T7-P7",
                        "Channel 4: P7-O1",
                        "Channel 5: FP1-F3",
                        "Channel 6: F3-C3",
                        "Channel 7: C3-P3",
                        "Channel 8: P3-O1",
                        "Channel 9: FZ-CZ",
                        "Channel 10: CZ-PZ",
                        "Channel 11: FP2-F4",
                        "Channel 12: F4-C4",
                        "Channel 13: C4-P4",
                        "Channel 14: P4-O2",
                        "Channel 15: FP2-F8",
                        "Channel 16: F8-T8",
                        "Channel 17: T8-P8",
                        "Channel 18: P8-O2",
                        "",
                        "File Name: chb01_01.edf",
                        "File Start Time: 23:44:29",
                        "File End Time: 24:44:29",
                        "Number of Seizures in File: 0",
                        "",
                        "File Name: chb01_03.edf",
                        "File Start Time: 13:43:04",
                        "File End Time: 14:43:04",
                        "Number of Seizures in File: 1",
                        "Seizure Start Time: 2996 seconds",
                        "Seizure End Time: 3036 seconds",
                        "",
                        "Channels changed:",
                        "Channel 1: FP1-F7",
                        "",
                        "File Name: chb01_bad.edf",
                        "File Start Time: 15:00:00",
                        "File End Time: 15:00:02",
                        "Number of Seizures in File: 0",
                    ]
                ),
                encoding="utf-8",
            )
            parsed = parse_chbmit_summary(chb01_dir / "chb01-summary.txt")
            self.assertEqual(len(parsed["recordings"]), 3)

            recordings, seizures = build_chbmit_tables(
                data_root=root,
                patient_to_group={"chb01": "P01"},
                verify_edf=False,
            )
            self.assertEqual([r.recording_ordinal for r in recordings], [1, 2, 3])
            self.assertEqual(recordings[0].duration_seconds, 3600.0)
            self.assertFalse(recordings[1].excluded)
            self.assertTrue(recordings[2].excluded)
            self.assertIn("missing_standard_channel", recordings[2].exclusion_reasons)
            self.assertIn("duration_lt_window", recordings[2].exclusion_reasons)

            self.assertEqual(len(seizures), 1)
            self.assertEqual(seizures[0].start_sample, 2996 * 256)
            self.assertEqual(seizures[0].end_sample, 3036 * 256)

    def test_select_seizures_returns_at_least_ten_balanced_across_groups(self):
        seizures = [
            SeizureRecord(
                group_id=f"P0{g}",
                patient_id=f"chb0{g}",
                edf_file=f"chb0{g}_{i}.edf",
                relative_path=f"chb0{g}/chb0{g}_{i}.edf",
                recording_ordinal=i,
                seizure_index_in_file=1,
                seizure_index_in_group=i,
                sampling_rate_hz=256.0,
                start_sec=100.0,
                end_sec=120.0,
                duration_sec=20.0,
                start_sample=25600,
                end_sample=30720,
                duration_samples=5120,
                excluded=False,
                exclusion_reasons="",
            )
            for g in range(1, 7)
            for i in range(1, 4)
        ]
        selected = select_seizures_for_verification(seizures, min_count=12)
        self.assertEqual(len(selected), 12)
        self.assertEqual(len({s.group_id for s in selected}), 6)

    def test_local_chbmit_summaries_match_split_manifest_if_present(self):
        repo_root = Path(__file__).resolve().parents[1]
        data_root = Path(os.environ.get("CHBMIT_DATA_ROOT", repo_root / "data/chbmit"))
        if not (data_root / "chb01" / "chb01-summary.txt").exists():
            self.skipTest("Local CHB-MIT summary directory not available")

        recordings, seizures = build_chbmit_tables(data_root=data_root, verify_edf=False)
        self.assertEqual(sum(1 for rec in recordings if rec.excluded), 0)
        self.assertEqual(len(seizures), 43)

        manifest = json.loads(Path("configs/splits/outer_inner_folds.json").read_text(encoding="utf-8"))
        for fold in manifest["fold_design"]["folds"]:
            for example in fold["gradcam_examples"]:
                group_id = example["group_id"]
                first_sz = next(sz for sz in seizures if sz.group_id == group_id and sz.seizure_index_in_group == 1)
                self.assertEqual(first_sz.recording_ordinal, example["seizure_window"]["recording_ordinal"])
                self.assertEqual(first_sz.start_sample, example["seizure_window"]["window_start_sample"])

    def test_plot_seizure_verification_with_synthetic_edf_and_missing_edf(self):
        config = load_base_config("configs/base.yaml")
        channels = list(config["data"]["channel_order"])
        seizure = SeizureRecord(
            group_id="P01",
            patient_id="chb01",
            edf_file="synthetic_01.edf",
            relative_path="chb01/synthetic_01.edf",
            recording_ordinal=1,
            seizure_index_in_file=1,
            seizure_index_in_group=1,
            sampling_rate_hz=256.0,
            start_sec=5.0,
            end_sec=10.0,
            duration_sec=5.0,
            start_sample=1280,
            end_sample=2560,
            duration_samples=1280,
            excluded=False,
            exclusion_reasons="",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_result = plot_seizure_verification(
                seizure=seizure,
                data_root=tmp,
                output_path=tmp / "missing.png",
                channel_order=channels,
            )
            self.assertEqual(missing_result["status"], "missing_edf")

            try:
                import mne
            except ImportError:
                self.skipTest("mne is required for EDF plotting verification")

            info = mne.create_info(ch_names=channels + ["T8-P8"], sfreq=256.0, ch_types="eeg")
            rng = np.random.default_rng(42)
            raw = mne.io.RawArray(rng.normal(0, 20e-6, size=(len(channels) + 1, 256 * 20)), info, verbose=False)
            edf_path = tmp / "chb01" / "synthetic_01.edf"
            edf_path.parent.mkdir(parents=True, exist_ok=True)
            edf_path.write_bytes(b"synthetic")

            plot_path = tmp / "out" / "sz1.png"
            with patch("mne.io.read_raw_edf", return_value=raw):
                plotted = plot_seizure_verification(
                    seizure=seizure,
                    data_root=tmp,
                    output_path=plot_path,
                    channel_order=channels,
                )
            self.assertEqual(plotted["status"], "plotted")
            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 0)
