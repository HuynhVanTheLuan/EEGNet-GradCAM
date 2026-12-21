"""Lazy, patient-grouped windows from the project's filtered CHB-MIT FIF files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import mne
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Recording:
    group: str
    key: str
    path: Path
    samples: int
    events: tuple[tuple[int, int], ...]


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _key(row: dict, field: str) -> tuple[str, str]:
    return row["group_id"], row[field].replace("\\", "/")


def load_recordings(root: Path, inventory: Path, annotations: Path) -> list[Recording]:
    """Join the filtered manifest to eligible inventory and half-open sample labels."""
    eligible = {}
    for row in _rows(inventory):
        if row["excluded"].lower() == "true":
            continue
        key = _key(row, "relative_path")
        if key in eligible:
            raise ValueError("Duplicate inventory entry")
        eligible[key] = int(row["duration_samples"])
    events: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for row in _rows(annotations):
        if row["excluded"].lower() == "true":
            continue
        key = _key(row, "relative_path")
        start, end = int(row["start_sample"]), int(row["end_sample"])
        if key not in eligible or not 0 <= start < end <= eligible[key]:
            raise ValueError("Annotation does not match an eligible recording")
        if float(row["sampling_rate_hz"]) != 256:
            raise ValueError("Annotation sampling rate must be 256 Hz")
        events.setdefault(key, []).append((start, end))

    records = []
    seen = set()
    for row in _rows(root / "no_ica_manifest.csv"):
        key = _key(row, "source_edf")
        if key in seen or key not in eligible:
            raise ValueError("Duplicate or ineligible filtered recording")
        seen.add(key)
        if float(row["sampling_rate_hz"]) != 256:
            raise ValueError("Filtered recording sampling rate must be 256 Hz")
        samples = eligible[key]
        if abs(float(row["duration_seconds"]) * 256 - samples) > 1:
            raise ValueError("Filtered and inventory durations differ")
        path = root / row["output_fif"]
        if not path.is_file():
            raise FileNotFoundError("A filtered recording is missing")
        records.append(Recording(*key, path, samples, tuple(events.get(key, ()))))
    if seen != set(eligible):
        raise ValueError("Filtered manifest is incomplete for the eligible inventory")
    return sorted(records, key=lambda record: (record.group, record.key))


def window_labels(samples: int, events: tuple[tuple[int, int], ...],
                  window: int = 1024, stride: int = 128,
                  min_overlap: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return grid starts and labels using the union of annotated intervals."""
    if samples < 0 or window <= 0 or stride <= 0 or not 0 < min_overlap <= 1:
        raise ValueError("Invalid window parameters")
    starts = np.arange(0, max(0, samples - window + 1), stride, dtype=np.int64)
    merged: list[list[int]] = []
    for start, end in sorted(events):
        if not 0 <= start < end <= samples:
            raise ValueError("Invalid seizure interval")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    overlap = np.zeros(starts.shape, dtype=np.int64)
    for start, end in merged:
        left = np.searchsorted(starts, start - window, side="right")
        right = np.searchsorted(starts, end, side="left")
        selected = starts[left:right]
        overlap[left:right] += np.maximum(
            0, np.minimum(selected + window, end) - np.maximum(selected, start)
        )
    return starts, (overlap >= window * min_overlap).astype(np.int64)


def open_recording(record: Recording, channels: list[str]):
    raw = mne.io.read_raw_fif(record.path, preload=False, verbose="ERROR")
    if raw.ch_names != channels or abs(raw.info["sfreq"] - 256) > 1e-6:
        raw.close()
        raise ValueError("Recording channels or sampling rate do not match configuration")
    if raw.n_times != record.samples:
        raw.close()
        raise ValueError("Recording length does not match inventory")
    return raw


def read_segment(raw, start: int, stop: int, ica=None) -> np.ndarray:
    """Read a bounded segment and optionally apply the already fitted fold ICA."""
    data = raw.get_data(start=start, stop=stop)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite EEG samples")
    if ica is not None:
        segment = mne.io.RawArray(data, raw.info.copy(), verbose="ERROR")
        ica.apply(segment, verbose="ERROR")
        data = segment.get_data()
        if not np.isfinite(data).all():
            raise ValueError("Non-finite ICA output")
    return data


def training_fingerprint(records: list[Recording], channels: list[str], variant: str,
                         ica_signature: str = "") -> str:
    # Local file size and modification time detect replacement of filtered data.
    payload = [(r.group, r.key, r.samples, r.path.stat().st_size,
                r.path.stat().st_mtime_ns) for r in records]
    encoded = json.dumps([payload, channels, variant, ica_signature], sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def fit_channel_stats(records: list[Recording], channels: list[str], *,
                      variant: str, ica=None, ica_signature: str = "",
                      chunk_samples: int = 256 * 60) -> dict:
    """Population moments over each unique train sample, using bounded reads."""
    if not records or chunk_samples <= 0:
        raise ValueError("Training recordings and a positive chunk size are required")
    count = 0
    mean = np.zeros(len(channels), dtype=np.float64)
    m2 = np.zeros_like(mean)
    for record in records:
        raw = open_recording(record, channels)
        try:
            for start in range(0, record.samples, chunk_samples):
                data = read_segment(raw, start, min(start + chunk_samples, record.samples), ica)
                n = data.shape[1]
                chunk_mean = data.mean(axis=1)
                chunk_m2 = ((data - chunk_mean[:, None]) ** 2).sum(axis=1)
                delta = chunk_mean - mean
                total = count + n
                m2 += chunk_m2 + delta ** 2 * count * n / total
                mean += delta * n / total
                count = total
        finally:
            raw.close()
    std = np.sqrt(m2 / count)
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Training channel has invalid or zero variance")
    return {
        "sample_count": count, "mean": mean.tolist(), "std": std.tolist(),
        "channels": channels, "variant": variant,
        "fingerprint": training_fingerprint(records, channels, variant, ica_signature),
    }


class EEGWindowDataset(Dataset):
    """Map-style dataset with per-process lazy FIF handles and train-only scaling."""

    def __init__(self, records: list[Recording], channels: list[str], stats: dict, *,
                 window: int = 1024, stride: int = 128, min_overlap: float = 0.5,
                 ica=None):
        if stats["channels"] != channels:
            raise ValueError("Normalization channel order differs")
        self.mean = np.asarray(stats["mean"], dtype=np.float64)[:, None]
        self.std = np.asarray(stats["std"], dtype=np.float64)[:, None]
        if (self.mean.shape != (len(channels), 1) or self.std.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError("Invalid normalization statistics")
        self.records = records
        self.channels = channels
        self.window = window
        self.ica = ica
        self.indices = [window_labels(r.samples, r.events, window, stride, min_overlap)
                        for r in records]
        self.ends = np.cumsum([len(starts) for starts, _ in self.indices], dtype=np.int64)
        self._raw = None
        self._record_index = None
        self._pid = None

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def close(self):
        if self._raw is not None:
            self._raw.close()
        self._raw = self._record_index = self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_raw=None, _record_index=None, _pid=None)
        return state

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record_index = int(np.searchsorted(self.ends, index, side="right"))
        offset = index - (int(self.ends[record_index - 1]) if record_index else 0)
        starts, labels = self.indices[record_index]
        start = int(starts[offset])
        if self._pid != os.getpid() or self._record_index != record_index:
            self.close()
            self._raw = open_recording(self.records[record_index], self.channels)
            self._record_index = record_index
            self._pid = os.getpid()
        data = read_segment(self._raw, start, start + self.window, self.ica)
        data = ((data - self.mean) / self.std).astype(np.float32)
        return torch.from_numpy(data), torch.tensor(int(labels[offset]), dtype=torch.long)
