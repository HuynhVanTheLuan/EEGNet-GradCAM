"""Fold-specific ICA helpers for the CHB-MIT preprocessing pipeline."""

from __future__ import annotations

import mne
from mne.preprocessing import ICA


def fit_training_fold_ica(
    clean_training_segments: list[mne.io.BaseRaw],
    *,
    random_state: int = 42,
    n_components: float = 0.99,
    decim: int = 3,
) -> tuple[ICA, mne.io.BaseRaw]:
    """Fit Extended Infomax ICA using only clean segments from fold-train groups.

    Inputs must already have the configured 18 channels, channel order, 256 Hz
    sampling rate and 0.5–40 Hz bandpass. A separate copy is
    high-passed at 1 Hz for ICA fitting, as specified in docs/protocol.md.
    """
    if not clean_training_segments:
        raise ValueError("At least one clean training EEG segment is required")

    expected_channels = clean_training_segments[0].ch_names
    expected_sfreq = float(clean_training_segments[0].info["sfreq"])
    for number, segment in enumerate(clean_training_segments, start=1):
        if segment.ch_names != expected_channels:
            raise ValueError(
                f"Training segment {number} has a different channel list/order"
            )
        if abs(float(segment.info["sfreq"]) - expected_sfreq) > 1e-9:
            raise ValueError(f"Training segment {number} has a different sampling rate")

    fit_raw = mne.concatenate_raws(
        [segment.copy() for segment in clean_training_segments],
        preload=True,
        verbose="ERROR",
    )
    fit_raw.filter(
        l_freq=1.0,
        h_freq=40.0,
        picks="eeg",
        method="fir",
        phase="zero",
        verbose="ERROR",
    )

    ica = ICA(
        n_components=n_components,
        method="infomax",
        fit_params={"extended": True},
        random_state=random_state,
        max_iter=500,
    )
    ica.fit(fit_raw, picks="eeg", decim=decim, verbose="ERROR")
    return ica, fit_raw


def apply_fold_ica(
    raw: mne.io.BaseRaw,
    ica: ICA,
    excluded_components: list[int] | None = None,
) -> mne.io.BaseRaw:
    """Apply the already-fitted fold ICA to one recording, returning a copy."""
    if raw.ch_names != ica.ch_names:
        raise ValueError(
            "Input channel names/order do not match the channels used to fit ICA"
        )
    excluded_components = excluded_components or []
    invalid = [
        index for index in excluded_components
        if index < 0 or index >= ica.n_components_
    ]
    if invalid:
        raise ValueError(
            f"ICA exclusions {invalid} are invalid; valid indices are "
            f"0 through {ica.n_components_ - 1}"
        )

    cleaned = raw.copy()
    ica.exclude = sorted(set(excluded_components))
    ica.apply(cleaned, verbose="ERROR")
    return cleaned
