"""Create the filtered, no-ICA branch, one EDF at a time.

Example from the repository root:
    python scripts/preprocess_chbmit_no_ica.py --limit-recordings 1

This is a small smoke run for checking one file. Remove --limit-recordings 1
to process all EDF files belonging to the selected six patient groups.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import mne
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.filtering import prepare_eeg  # noqa: E402


CASE_TO_GROUP = {
    "chb01": "P01",
    "chb21": "P01",
    "chb03": "P02",
    "chb05": "P03",
    "chb08": "P04",
    "chb14": "P05",
    "chb23": "P06",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter CHB-MIT EDF files and save the no-ICA filtered branch."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Folder containing CHB-MIT patient folders and EDF files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "chbmit_preprocessing",
        help="Folder where filtered EEG files and their index will be saved.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "base.yaml",
        help="Project configuration containing channel order and filter settings.",
    )
    parser.add_argument(
        "--limit-recordings",
        type=int,
        default=None,
        help="Process only the first N EDF files, for a small pipeline check.",
    )
    parser.add_argument(
        "--group",
        choices=sorted(set(CASE_TO_GROUP.values())),
        default=None,
        help="Process only one pseudonymous patient group, such as P01.",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"CHB-MIT data folder not found: {data_root}")
    if args.limit_recordings is not None and args.limit_recordings < 1:
        raise ValueError("--limit-recordings must be at least 1")

    with args.config.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    data_config = config["data"]
    channel_order = data_config["channel_order"]
    sampling_rate_hz = float(data_config["sampling_rate_hz"])
    bandpass_hz = tuple(float(x) for x in data_config["bandpass_hz"])

    files = []
    for edf in sorted(data_root.rglob("*.edf")):
        case = next((part.lower() for part in edf.parts if part.lower() in CASE_TO_GROUP), None)
        if case is None:
            continue
        group = CASE_TO_GROUP[case]
        if args.group is None or group == args.group:
            files.append((edf, case, group))
    if args.limit_recordings is not None:
        files = files[: args.limit_recordings]
    if not files:
        raise FileNotFoundError(
            f"No selected CHB-MIT EDF files found under {data_root}. "
            "Expected patient folders such as chb01, chb03, or chb23."
        )

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "no_ica_manifest.csv"
    fields = [
        "group_id",
        "case_folder",
        "source_edf",
        "output_fif",
        "sampling_rate_hz",
        "channel_count",
        "duration_seconds",
        "samples",
    ]

    manifest_rows = {}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                manifest_rows[row["source_edf"]] = row

    for number, (edf_path, case, group) in enumerate(files, start=1):
        relative = edf_path.relative_to(data_root)
        destination = (
            output_root
            / "no_ica"
            / group
            / relative.parent
            / f"{edf_path.stem}_raw.fif"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        print(f"[{number}/{len(files)}] Processing group {group}")
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
        filtered = prepare_eeg(
            raw,
            channel_order,
            sampling_rate_hz=sampling_rate_hz,
            bandpass_hz=bandpass_hz,
        )
        filtered.save(
            destination,
            overwrite=True,
            fmt="single",
            split_size="2GB",
            verbose="ERROR",
        )
        manifest_rows[str(relative)] = {
            "group_id": group,
            "case_folder": case,
            "source_edf": str(relative),
            "output_fif": str(destination.relative_to(output_root)),
            "sampling_rate_hz": float(filtered.info["sfreq"]),
            "channel_count": len(filtered.ch_names),
            "duration_seconds": filtered.n_times / float(filtered.info["sfreq"]),
            "samples": filtered.n_times,
        }
        with manifest.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                manifest_rows[key] for key in sorted(manifest_rows)
            )
        del raw, filtered

    print(f"Done. Filtered files are under: {output_root / 'no_ica'}")
    print(f"File index: {manifest}")


if __name__ == "__main__":
    main()
