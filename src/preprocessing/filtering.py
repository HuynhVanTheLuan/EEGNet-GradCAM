"""Filtering and channel checks for CHB-MIT EEG recordings."""

from __future__ import annotations

import re
import warnings

import mne


def prepare_eeg(
    raw: mne.io.BaseRaw,
    channel_order: list[str],
    *,
    sampling_rate_hz: float = 256.0,
    bandpass_hz: tuple[float, float] = (0.5, 40.0),
) -> mne.io.BaseRaw:
    """Return a filtered copy with the requested channels in a fixed order.

    The input is not modified. A missing required channel is an error; we do
    not silently create a zero-filled or otherwise synthetic EEG channel.
    """
    if not channel_order:
        raise ValueError("channel_order must contain at least one EEG channel")
    if len(set(channel_order)) != len(channel_order):
        raise ValueError("channel_order contains duplicate channel names")

    # EDF may contain duplicate labels. MNE makes duplicate names unique by
    # adding suffixes such as "-0" and "-1". Pick the first occurrence in
    # the EDF, which preserves the project's canonical first montage channel.
    source_for_target: dict[str, str] = {}
    for target in channel_order:
        candidates = [
            name for name in raw.ch_names
            if name == target or re.fullmatch(re.escape(target) + r"-\d+", name)
        ]
        if not candidates:
            continue
        source_for_target[target] = candidates[0]
        if len(candidates) > 1:
            warnings.warn(
                f"Duplicate EDF channel {target!r}; using the first occurrence "
                f"({candidates[0]!r}) in the source file.",
                stacklevel=2,
            )

    missing = [name for name in channel_order if name not in source_for_target]
    if missing:
        raise ValueError(f"Recording is missing required channels: {missing}")

    low_hz, high_hz = bandpass_hz
    if low_hz <= 0 or high_hz <= low_hz:
        raise ValueError(f"Invalid bandpass range: {bandpass_hz}")

    source_order = [source_for_target[name] for name in channel_order]
    eeg = raw.copy().pick(source_order)
    eeg.rename_channels({source: target for target, source in source_for_target.items()})
    eeg.reorder_channels(channel_order)
    if eeg.ch_names != channel_order:
        raise RuntimeError("Could not put EEG channels in the configured order")
    eeg.set_channel_types({name: "eeg" for name in channel_order}, verbose="ERROR")

    sfreq = float(eeg.info["sfreq"])
    if abs(sfreq - sampling_rate_hz) > 1e-6:
        raise ValueError(f"Expected {sampling_rate_hz} Hz, got {sfreq} Hz")
    if high_hz >= sfreq / 2:
        raise ValueError("Bandpass high cutoff must be below Nyquist")

    eeg.filter(
        l_freq=low_hz,
        h_freq=high_hz,
        picks="eeg",
        method="fir",
        phase="zero",
        verbose="ERROR",
    )

    # CHB-MIT EDF headers can encode a measurement date outside the range
    # supported by FIF. The project uses elapsed seconds from each EDF (and
    # seizure times from the summary), so the absolute acquisition date is
    # unnecessary. Removing it does not alter the EEG samples or their timing
    # relative to the start of the recording.
    eeg.set_meas_date(None)

    return eeg
