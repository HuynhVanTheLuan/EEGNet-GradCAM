"""Parse CHB-MIT summary files into sample-indexed seizure labels and QA tables."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import yaml

CHBMIT_PATIENT_TO_GROUP: dict[str, str] = {
    "chb01": "P01",
    "chb21": "P01",
    "chb03": "P02",
    "chb05": "P03",
    "chb08": "P04",
    "chb14": "P05",
    "chb23": "P06",
}

_SAMPLING_RE = re.compile(r"^Data Sampling Rate:\s*([0-9]+(?:\.[0-9]+)?)\s*Hz", re.IGNORECASE)
_CHANNEL_RE = re.compile(r"^Channel\s+\d+:\s*(.+)$", re.IGNORECASE)
_FILE_NAME_RE = re.compile(r"^File Name:\s*(.+)$", re.IGNORECASE)
_START_TIME_RE = re.compile(r"^File Start Time:\s*(\d{1,2}:\d{2}:\d{2})", re.IGNORECASE)
_END_TIME_RE = re.compile(r"^File End Time:\s*(\d{1,2}:\d{2}:\d{2})", re.IGNORECASE)
_NUM_SEIZURES_RE = re.compile(r"^Number of Seizures in File:\s*(\d+)", re.IGNORECASE)
_SEIZURE_START_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds?",
    re.IGNORECASE,
)
_SEIZURE_END_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+End Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds?",
    re.IGNORECASE,
)


@dataclass
class RecordingRecord:
    """Metadata and file-exclusion status for one CHB-MIT EDF recording."""

    group_id: str
    patient_id: str
    edf_file: str
    relative_path: str
    recording_ordinal: int
    sampling_rate_hz: float
    file_start_time: str
    file_end_time: str
    duration_seconds: float
    duration_samples: int
    declared_seizures: int
    parsed_seizures: int
    n_summary_channels: int
    missing_standard_channels: str
    edf_exists: bool
    excluded: bool
    exclusion_reasons: str


@dataclass
class SeizureRecord:
    """Sample-indexed seizure annotation parsed from a CHB-MIT summary file."""

    group_id: str
    patient_id: str
    edf_file: str
    relative_path: str
    recording_ordinal: int
    seizure_index_in_file: int
    seizure_index_in_group: int
    sampling_rate_hz: float
    start_sec: float
    end_sec: float
    duration_sec: float
    start_sample: int
    end_sample: int
    duration_samples: int
    excluded: bool
    exclusion_reasons: str


def load_base_config(config_path: Path | str = Path("configs/base.yaml")) -> dict[str, Any]:
    """Load the project YAML configuration."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _parse_clock_seconds(clock_str: str) -> int:
    parts = clock_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid clock format: {clock_str!r}")
    hours, minutes, seconds = (int(part) for part in parts)
    return hours * 3600 + minutes * 60 + seconds


def _compute_duration_seconds(start_time: str, end_time: str) -> float:
    start_sec = _parse_clock_seconds(start_time)
    end_sec = _parse_clock_seconds(end_time)
    if end_sec <= start_sec:
        end_sec += 86400
    return float(end_sec - start_sec)


def _evaluate_summary_exclusions(
    sampling_rate_hz: float,
    expected_sampling_rate_hz: float,
    duration_seconds: float,
    min_window_seconds: float,
    summary_channels: Sequence[str],
    required_channels: Sequence[str],
    declared_seizures: int,
    seizure_pairs: Sequence[tuple[float, float]],
) -> tuple[list[str], list[str]]:
    missing_channels = [ch for ch in required_channels if ch not in summary_channels]
    reasons: list[str] = []
    if missing_channels:
        reasons.append("missing_standard_channel")
    if abs(sampling_rate_hz - expected_sampling_rate_hz) > 1e-6:
        reasons.append("invalid_sampling_rate")
    if duration_seconds < min_window_seconds:
        reasons.append("duration_lt_window")
    if declared_seizures != len(seizure_pairs):
        reasons.append("invalid_seizure_interval")
    else:
        for start_sec, end_sec in seizure_pairs:
            if start_sec < 0 or end_sec <= start_sec or end_sec > duration_seconds:
                reasons.append("invalid_seizure_interval")
                break
    return missing_channels, reasons


def _verify_edf_with_mne(
    edf_path: Path,
    expected_sampling_rate_hz: float,
    required_channels: Sequence[str],
    min_window_samples: int,
) -> list[str]:
    import mne

    reasons: list[str] = []
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    except Exception:
        return ["unreadable_edf"]

    if abs(float(raw.info["sfreq"]) - expected_sampling_rate_hz) > 1e-6:
        reasons.append("invalid_sampling_rate")
    try:
        _pick_unique_channel_indices(raw.ch_names, required_channels)
    except ValueError:
        reasons.append("missing_standard_channel")
    if int(raw.n_times) < min_window_samples:
        reasons.append("duration_lt_window")
    return reasons


def parse_chbmit_summary(
    summary_path: Path | str,
    patient_id: str | None = None,
    group_id: str | None = None,
) -> dict[str, Any]:
    """Parse one CHB-MIT ``*-summary.txt`` file into structured recording entries."""
    path = Path(summary_path)
    resolved_patient = patient_id or path.parent.name
    resolved_group = group_id or CHBMIT_PATIENT_TO_GROUP.get(resolved_patient, resolved_patient)

    sampling_rate_hz: float | None = None
    active_channels: list[str] = []
    reading_channels = False
    recordings: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending_start: float | None = None

    def _flush_current() -> None:
        nonlocal current, pending_start
        if current is not None:
            recordings.append(current)
            current = None
        pending_start = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()

            if not line:
                reading_channels = False
                continue

            if line.lower().startswith("channels in edf files:") or line.lower().startswith(
                "channels changed:"
            ):
                _flush_current()
                active_channels = []
                reading_channels = True
                continue

            if set(line) == {"*"}:
                continue

            sampling_match = _SAMPLING_RE.match(line)
            if sampling_match:
                sampling_rate_hz = float(sampling_match.group(1))
                continue

            if reading_channels:
                channel_match = _CHANNEL_RE.match(line)
                if channel_match:
                    active_channels.append(channel_match.group(1).strip())
                    continue
                reading_channels = False

            file_match = _FILE_NAME_RE.match(line)
            if file_match:
                _flush_current()
                edf_file = file_match.group(1).strip()
                current = {
                    "group_id": resolved_group,
                    "patient_id": resolved_patient,
                    "edf_file": edf_file,
                    "relative_path": f"{resolved_patient}/{edf_file}",
                    "sampling_rate_hz": sampling_rate_hz if sampling_rate_hz is not None else 0.0,
                    "file_start_time": "",
                    "file_end_time": "",
                    "declared_seizures": 0,
                    "seizures": [],
                    "summary_channels": list(active_channels),
                }
                continue

            if current is None:
                continue

            start_match = _START_TIME_RE.match(line)
            if start_match:
                current["file_start_time"] = start_match.group(1)
                continue

            end_match = _END_TIME_RE.match(line)
            if end_match:
                current["file_end_time"] = end_match.group(1)
                continue

            num_match = _NUM_SEIZURES_RE.match(line)
            if num_match:
                current["declared_seizures"] = int(num_match.group(1))
                continue

            sz_start_match = _SEIZURE_START_RE.match(line)
            if sz_start_match:
                pending_start = float(sz_start_match.group(1))
                continue

            sz_end_match = _SEIZURE_END_RE.match(line)
            if sz_end_match and pending_start is not None:
                current["seizures"].append((pending_start, float(sz_end_match.group(1))))
                pending_start = None

    _flush_current()
    return {
        "group_id": resolved_group,
        "patient_id": resolved_patient,
        "sampling_rate_hz": sampling_rate_hz,
        "recordings": recordings,
    }


def build_chbmit_tables(
    data_root: Path | str,
    config_path: Path | str = Path("configs/base.yaml"),
    patient_to_group: dict[str, str] | None = None,
    verify_edf: bool = True,
) -> tuple[list[RecordingRecord], list[SeizureRecord]]:
    """Parse all selected CHB-MIT summary files into recording and seizure tables."""
    root = Path(data_root)
    config = load_base_config(config_path)
    data_cfg = config["data"]
    expected_sfreq = float(data_cfg["sampling_rate_hz"])
    min_window_seconds = float(data_cfg["window_seconds"])
    min_window_samples = int(round(min_window_seconds * expected_sfreq))
    required_channels = list(data_cfg["channel_order"])
    mapping = patient_to_group or CHBMIT_PATIENT_TO_GROUP

    raw_entries: list[dict[str, Any]] = []
    for patient_id, group_id in mapping.items():
        summary_path = root / patient_id / f"{patient_id}-summary.txt"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing CHB-MIT summary file: {summary_path}")
        parsed = parse_chbmit_summary(summary_path, patient_id=patient_id, group_id=group_id)
        raw_entries.extend(parsed["recordings"])

    # Assign 1-based recording_ordinal within each group_id after lexicographic sorting.
    entries_by_group: dict[str, list[dict[str, Any]]] = {}
    for entry in raw_entries:
        entries_by_group.setdefault(entry["group_id"], []).append(entry)

    recording_records: list[RecordingRecord] = []
    seizure_records: list[SeizureRecord] = []

    for group_id in sorted(entries_by_group):
        group_entries = sorted(entries_by_group[group_id], key=lambda item: item["relative_path"])
        group_seizure_idx = 0

        for ordinal, entry in enumerate(group_entries, start=1):
            sfreq = float(entry["sampling_rate_hz"])
            duration_sec = _compute_duration_seconds(entry["file_start_time"], entry["file_end_time"])
            duration_samples = int(round(duration_sec * sfreq))

            missing_channels, reasons = _evaluate_summary_exclusions(
                sampling_rate_hz=sfreq,
                expected_sampling_rate_hz=expected_sfreq,
                duration_seconds=duration_sec,
                min_window_seconds=min_window_seconds,
                summary_channels=entry["summary_channels"],
                required_channels=required_channels,
                declared_seizures=entry["declared_seizures"],
                seizure_pairs=entry["seizures"],
            )

            edf_path = root / entry["relative_path"]
            edf_exists = edf_path.is_file()
            if verify_edf and edf_exists:
                for reason in _verify_edf_with_mne(
                    edf_path=edf_path,
                    expected_sampling_rate_hz=expected_sfreq,
                    required_channels=required_channels,
                    min_window_samples=min_window_samples,
                ):
                    if reason not in reasons:
                        reasons.append(reason)

            excluded = bool(reasons)
            reason_str = ";".join(reasons)

            recording_records.append(
                RecordingRecord(
                    group_id=group_id,
                    patient_id=entry["patient_id"],
                    edf_file=entry["edf_file"],
                    relative_path=entry["relative_path"],
                    recording_ordinal=ordinal,
                    sampling_rate_hz=sfreq,
                    file_start_time=entry["file_start_time"],
                    file_end_time=entry["file_end_time"],
                    duration_seconds=duration_sec,
                    duration_samples=duration_samples,
                    declared_seizures=entry["declared_seizures"],
                    parsed_seizures=len(entry["seizures"]),
                    n_summary_channels=len(entry["summary_channels"]),
                    missing_standard_channels=";".join(missing_channels),
                    edf_exists=edf_exists,
                    excluded=excluded,
                    exclusion_reasons=reason_str,
                )
            )

            for file_sz_idx, (start_sec, end_sec) in enumerate(entry["seizures"], start=1):
                group_seizure_idx += 1
                start_sample = int(round(start_sec * sfreq))
                end_sample = int(round(end_sec * sfreq))
                seizure_records.append(
                    SeizureRecord(
                        group_id=group_id,
                        patient_id=entry["patient_id"],
                        edf_file=entry["edf_file"],
                        relative_path=entry["relative_path"],
                        recording_ordinal=ordinal,
                        seizure_index_in_file=file_sz_idx,
                        seizure_index_in_group=group_seizure_idx,
                        sampling_rate_hz=sfreq,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        duration_sec=end_sec - start_sec,
                        start_sample=start_sample,
                        end_sample=end_sample,
                        duration_samples=end_sample - start_sample,
                        excluded=excluded,
                        exclusion_reasons=reason_str,
                    )
                )

    return recording_records, seizure_records


def select_seizures_for_verification(
    seizures: Sequence[SeizureRecord],
    min_count: int = 12,
) -> list[SeizureRecord]:
    """Select >= ``min_count`` valid seizures round-robin across patient groups."""
    by_group: dict[str, list[SeizureRecord]] = {}
    for seizure in seizures:
        if not seizure.excluded:
            by_group.setdefault(seizure.group_id, []).append(seizure)

    selected: list[SeizureRecord] = []
    group_ids = sorted(by_group)
    depth = 0
    while len(selected) < min_count:
        added_this_round = False
        for group_id in group_ids:
            group_list = by_group[group_id]
            if depth < len(group_list):
                selected.append(group_list[depth])
                added_this_round = True
                if len(selected) >= min_count:
                    break
        if not added_this_round:
            break
        depth += 1
    return selected


def _pick_unique_channel_indices(ch_names: Sequence[str], target_channels: Sequence[str]) -> list[int]:
    """Return first matching index for each target channel (handles MNE ``-0`` duplicates)."""
    indices: list[int] = []
    for ch in target_channels:
        if ch in ch_names:
            indices.append(ch_names.index(ch))
        elif f"{ch}-0" in ch_names:
            indices.append(ch_names.index(f"{ch}-0"))
        else:
            raise ValueError(f"Required channel {ch!r} not found in EDF channels")
    return indices


def plot_seizure_verification(
    seizure: SeizureRecord,
    data_root: Path | str,
    output_path: Path | str,
    channel_order: Sequence[str],
    context_sec: float = 10.0,
    bandpass_hz: tuple[float, float] | None = (0.5, 40.0),
) -> dict[str, Any]:
    """Plot 18 bipolar channels around a seizure event to verify label alignment."""
    edf_path = Path(data_root) / seizure.relative_path
    out_file = Path(output_path)
    if not edf_path.is_file():
        return {
            "group_id": seizure.group_id,
            "relative_path": seizure.relative_path,
            "seizure_index_in_file": seizure.seizure_index_in_file,
            "start_sec": seizure.start_sec,
            "end_sec": seizure.end_sec,
            "start_sample": seizure.start_sample,
            "end_sample": seizure.end_sample,
            "status": "missing_edf",
            "plot_path": "",
        }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    picks = _pick_unique_channel_indices(raw.ch_names, channel_order)
    sfreq = float(raw.info["sfreq"])
    max_sec = float(raw.n_times - 1) / sfreq
    tmin = max(0.0, seizure.start_sec - context_sec)
    tmax = min(max_sec, seizure.end_sec + context_sec)

    segment = raw.copy().crop(tmin=tmin, tmax=tmax).load_data()
    if bandpass_hz is not None:
        segment.filter(l_freq=bandpass_hz[0], h_freq=bandpass_hz[1], picks=picks, verbose=False)

    data_uv = segment.get_data(picks=picks) * 1e6
    times = segment.times + tmin

    # Scale each channel by robust MAD/std so stacked traces stay readable.
    spread = np.median(np.std(data_uv, axis=1))
    spacing = max(float(spread) * 5.0, 50.0)

    fig, ax = plt.subplots(figsize=(14, 9), dpi=150)
    offsets = np.arange(len(channel_order))[::-1] * spacing
    for idx, ch_name in enumerate(channel_order):
        ax.plot(times, data_uv[idx] + offsets[idx], linewidth=0.55, color="#1f2937")

    ax.axvspan(seizure.start_sec, seizure.end_sec, color="#ef4444", alpha=0.18, label="Annotated seizure")
    ax.axvline(
        seizure.start_sec,
        color="#dc2626",
        linestyle="--",
        linewidth=1.2,
        label=f"Onset {seizure.start_sec:.1f}s (sample {seizure.start_sample})",
    )
    ax.axvline(
        seizure.end_sec,
        color="#2563eb",
        linestyle="--",
        linewidth=1.2,
        label=f"Offset {seizure.end_sec:.1f}s (sample {seizure.end_sample})",
    )
    ax.set_yticks(offsets)
    ax.set_yticklabels(channel_order, fontsize=8)
    ax.set_xlabel("Recording time (seconds)")
    ax.set_title(
        f"{seizure.group_id} ({seizure.relative_path}) | Seizure #{seizure.seizure_index_in_file} | "
        f"{seizure.start_sec:.1f}s–{seizure.end_sec:.1f}s "
        f"[samples {seizure.start_sample}–{seizure.end_sample})"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.close(fig)

    return {
        "group_id": seizure.group_id,
        "relative_path": seizure.relative_path,
        "seizure_index_in_file": seizure.seizure_index_in_file,
        "start_sec": seizure.start_sec,
        "end_sec": seizure.end_sec,
        "start_sample": seizure.start_sample,
        "end_sample": seizure.end_sample,
        "status": "plotted",
        "plot_path": str(out_file),
    }


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_chbmit_outputs(
    data_root: Path | str,
    output_dir: Path | str = Path("outputs/kiem_tra_nhan_con"),
    config_path: Path | str = Path("configs/base.yaml"),
    min_verification_plots: int = 12,
) -> dict[str, Any]:
    """Parse CHB-MIT summaries, write label/inventory CSVs, and verify >= 10 seizures."""
    out_dir = Path(output_dir)
    config = load_base_config(config_path)
    channel_order = list(config["data"]["channel_order"])
    bandpass = tuple(config["data"]["bandpass_hz"])

    recordings, seizures = build_chbmit_tables(
        data_root=data_root,
        config_path=config_path,
        verify_edf=True,
    )
    _write_csv([asdict(rec) for rec in recordings], out_dir / "kiem_ke_ban_ghi.csv")
    _write_csv([asdict(sz) for sz in seizures], out_dir / "nhan_cac_con.csv")

    selected = select_seizures_for_verification(seizures, min_count=min_verification_plots)
    verification_rows: list[dict[str, Any]] = []
    for sz in selected:
        stem = Path(sz.edf_file).stem
        plot_path = out_dir / "anh_kiem_tra_con" / (
            f"nhom_{sz.group_id}_{stem}_con_{sz.seizure_index_in_file:02d}.png"
        )
        verification_rows.append(
            plot_seizure_verification(
                seizure=sz,
                data_root=data_root,
                output_path=plot_path,
                channel_order=channel_order,
                bandpass_hz=(float(bandpass[0]), float(bandpass[1])),
            )
        )
    _write_csv(verification_rows, out_dir / "danh_sach_anh_kiem_tra.csv")

    plotted_count = sum(1 for row in verification_rows if row["status"] == "plotted")
    missing_edf_count = sum(1 for row in verification_rows if row["status"] == "missing_edf")
    excluded_count = sum(1 for rec in recordings if rec.excluded)
    return {
        "recordings_total": len(recordings),
        "recordings_excluded": excluded_count,
        "seizures_total": len(seizures),
        "verification_selected": len(verification_rows),
        "verification_plotted": plotted_count,
        "verification_missing_edf": missing_edf_count,
        "output_dir": str(out_dir),
    }
