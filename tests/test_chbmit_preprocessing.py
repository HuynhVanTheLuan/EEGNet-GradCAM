import unittest

import mne
import numpy as np

from src.preprocessing.filtering import prepare_eeg
from src.preprocessing.ica import apply_fold_ica, fit_training_fold_ica


class CHBMITPreprocessingTests(unittest.TestCase):
    def make_raw(self):
        rng = np.random.default_rng(42)
        info = mne.create_info(["A", "B", "C"], 256, "eeg")
        return mne.io.RawArray(rng.normal(0, 1e-6, (3, 4096)), info, verbose="ERROR")

    def test_filter_order_copy_and_validation(self):
        raw = self.make_raw()
        original = raw.get_data().copy()
        result = prepare_eeg(raw, ["C", "A", "B"])
        self.assertEqual(result.ch_names, ["C", "A", "B"])
        self.assertTrue(np.isfinite(result.get_data()).all())
        np.testing.assert_array_equal(raw.get_data(), original)
        with self.assertRaises(ValueError):
            prepare_eeg(raw, ["missing"])

    def test_ica_requires_training_and_checks_exclusions(self):
        with self.assertRaises(ValueError):
            fit_training_fold_ica([])
        raw = self.make_raw()
        ica, _ = fit_training_fold_ica([raw])
        cleaned = apply_fold_ica(raw, ica, [])
        self.assertEqual(cleaned.n_times, raw.n_times)
        with self.assertRaises(ValueError):
            apply_fold_ica(raw, ica, [ica.n_components_])
