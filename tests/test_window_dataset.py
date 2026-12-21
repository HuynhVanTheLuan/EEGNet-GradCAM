import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np
import torch

from src.preprocessing.window_dataset import (
    Recording, EEGWindowDataset, fit_channel_stats, window_labels,
)
from src.preprocessing.window_pipeline import make_loaders, prepare_stats, split_records


class WindowDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.channels = ["A", "B"]
        self.records = []
        for i, group in enumerate(["P01", "P02", "P03"]):
            data = np.arange(4096, dtype=float).reshape(2, 2048) * 1e-6 + i
            raw = mne.io.RawArray(data, mne.create_info(self.channels, 256, "eeg"), verbose="ERROR")
            path = Path(self.temp.name) / f"record{i}_raw.fif"
            raw.save(path, overwrite=True, verbose="ERROR")
            self.records.append(Recording(group, f"key{i}", path, 2048, ((512, 1536),)))
        self.fold = {"fold_id": "fold_1", "train": ["P01"], "validation": ["P02"],
                     "outer_test": ["P03"]}
        self.config = {"seed": 42, "data": {"channel_order": self.channels,
                       "sampling_rate_hz": 256, "window_seconds": 4.0,
                       "train_stride_seconds": {"non_seizure": 0.5, "seizure": 0.5},
                       "evaluation_stride_seconds": 0.5, "seizure_window_min_overlap": 0.5}}

    def test_grid_overlap_and_union(self):
        starts, labels = window_labels(2048, ((0, 400), (300, 600)))
        self.assertEqual(starts.tolist(), list(range(0, 1025, 128)))
        self.assertEqual(labels[0], 1)
        self.assertEqual(labels[1], 0)
        self.assertEqual(len(window_labels(1023, ())[0]), 0)
        self.assertEqual(window_labels(1024, ((0, 512),))[1].tolist(), [1])
        with self.assertRaises(ValueError):
            window_labels(1024, ((20, 1025),))

    def test_train_only_stats_and_lazy_loaders(self):
        stats = prepare_stats(self.records, self.fold, self.channels, "no_ica")
        expected = np.arange(4096, dtype=float).reshape(2, 2048) * 1e-6
        np.testing.assert_allclose(stats["mean"], expected.mean(axis=1), rtol=1e-6)
        np.testing.assert_allclose(stats["std"], expected.std(axis=1), rtol=1e-6)
        self.assertEqual(stats["sample_count"], 2048)
        loaders = make_loaders(self.records, self.fold, self.config, stats, batch_size=4)
        x, y = next(iter(loaders["validation"]))
        self.assertEqual(tuple(x.shape), (4, 2, 1024))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(y.dtype, torch.int64)
        self.assertGreater(float(x.mean()), 100)
        self.assertIsNone(loaders["train"].dataset._raw)
        for loader in loaders.values():
            loader.dataset.close()
        bad = dict(stats, fingerprint="wrong")
        with self.assertRaises(ValueError):
            make_loaders(self.records, self.fold, self.config, bad)

    def test_statistics_chunks_and_invalid_groups(self):
        stats = fit_channel_stats(self.records[:1], self.channels, variant="no_ica", chunk_samples=137)
        whole = fit_channel_stats(self.records[:1], self.channels, variant="no_ica")
        np.testing.assert_allclose(stats["mean"], whole["mean"])
        np.testing.assert_allclose(stats["std"], whole["std"])
        with self.assertRaises(ValueError):
            split_records(self.records[:2], self.fold)
        with self.assertRaises(ValueError):
            EEGWindowDataset(self.records, self.channels, dict(stats, std=[0, 1]))
        with self.assertRaises(ValueError):
            make_loaders(self.records, self.fold, self.config, {
                **stats, "fold_id": "fold_1", "ica_signature": ""}, variant="ica")


if __name__ == "__main__":
    unittest.main()
