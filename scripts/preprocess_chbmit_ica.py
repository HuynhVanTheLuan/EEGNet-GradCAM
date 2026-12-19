"""Fit and apply fold-specific ICA using the locked project protocol.

First fit each fold model using only clean segments from that fold's training
groups, inspect the saved fit data/model, and record only clear artifact
components in the review CSV. Then run with --stage apply.

Example:
  python scripts/preprocess_chbmit_ica.py --stage fit
  python scripts/preprocess_chbmit_ica.py --stage apply
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mne
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.ica import apply_fold_ica, fit_training_fold_ica  # noqa: E402


FIT_FIELDS = ["group_id", "source_edf", "start_seconds", "duration_seconds"]
REVIEW_FIELDS = ["fold_id", "component_index", "artifact_class", "reason"]
MANIFEST_FIELDS = [
    "fold_id", "group_id", "split", "source_edf", "input_no_ica_fif",
    "output_ica_fif", "sampling_rate_hz", "channel_count", "duration_seconds",
]


def ensure_fit_table(path: Path) -> None:
    """Create a blank fit-segment template, then require the user to fill it."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIT_FIELDS)
        writer.writeheader()
        for group in ["P01", "P02", "P03", "P04", "P05", "P06"]:
            writer.writerow(
                {
                    "group_id": group,
                    "source_edf": "",
                    "start_seconds": "",
                    "duration_seconds": "300",
                }
            )
    raise SystemExit(
        f"Created {path}. Fill one seizure-free 300–600 second segment per "
        "group using nhãn cơn đã kiểm kê, then rerun."
    )


def ensure_review_table(path: Path) -> None:
    """Create an empty manual-review table if one does not exist yet."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=REVIEW_FIELDS).writeheader()


def read_fit_segments(path: Path) -> dict[str, dict]:
    ensure_fit_table(path)
    fits: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            group = row["group_id"].strip()
            if not group:
                continue
            if not row["source_edf"].strip():
                continue
            if group in fits:
                raise ValueError(f"More than one ICA fit segment for {group}")
            duration = float(row["duration_seconds"])
            start = float(row["start_seconds"])
            if start < 0 or duration < 300 or duration > 600:
                raise ValueError(
                    f"{group}: use a clean segment of 300–600 seconds; got {duration}"
                )
            fits[group] = {
                "source_edf": row["source_edf"].strip().replace("\\", "/"),
                "start": start,
                "duration": duration,
            }
    return fits


def load_no_ica_manifest(output_root: Path) -> dict[tuple[str, str], dict]:
    path = output_root / "no_ica_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Finish the no-ICA preprocessing for the selected EDFs first."
        )
    records: dict[tuple[str, str], dict] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["group_id"], row["source_edf"].replace("\\", "/"))
            records[key] = row
    return records


def read_review_exclusions(path: Path, fold_id: str, n_components: int) -> list[int]:
    ensure_review_table(path)
    exclusions = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["fold_id"].strip() != fold_id:
                continue
            index = int(row["component_index"])
            artifact_class = row["artifact_class"].strip().lower()
            reason = row["reason"].strip()
            if artifact_class not in {"ocular", "muscle"}:
                raise ValueError(
                    f"{fold_id} component {index}: artifact_class must be ocular or muscle"
                )
            if not reason:
                raise ValueError(f"{fold_id} component {index}: add a review reason")
            if index < 0 or index >= n_components:
                raise ValueError(
                    f"{fold_id} component {index} is outside 0..{n_components - 1}"
                )
            exclusions.append(index)
    return sorted(set(exclusions))


def load_config_and_splits(config_path: Path, split_path: Path) -> tuple[dict, dict]:
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with split_path.open(encoding="utf-8") as f:
        splits = json.load(f)
    return config, splits


def fold_groups(fold: dict) -> dict[str, str]:
    return {
        **{group: "train" for group in fold["train"]},
        **{group: "validation" for group in fold["validation"]},
        **{group: "outer_test" for group in fold["outer_test"]},
    }


def fit_stage(
    fold: dict,
    fits: dict[str, dict],
    records: dict[tuple[str, str], dict],
    output_root: Path,
    *,
    channel_order: list[str],
    random_state: int,
) -> None:
    fold_id = fold["fold_id"]
    segments = []
    used_segments = []
    for group in fold["train"]:
        if group not in fits:
            raise ValueError(
                f"No clean ICA fit segment is set for training group {group}. "
                "Fill the local ICA fit-segment table."
            )
        fit_cfg = fits[group]
        record = records.get((group, fit_cfg["source_edf"]))
        if record is None:
            raise FileNotFoundError(
                f"The no-ICA manifest has no row for {group}/{fit_cfg['source_edf']}. "
                "Process that EDF with the no-ICA script first."
            )
        input_path = output_root / record["output_fif"]
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing filtered fit EDF: {input_path}")
        raw = mne.io.read_raw_fif(input_path, preload=True, verbose="ERROR")
        if raw.ch_names != channel_order:
            raise ValueError(f"{input_path}: channels do not match configs/base.yaml")
        start = fit_cfg["start"]
        end = start + fit_cfg["duration"]
        if end > raw.n_times / float(raw.info["sfreq"]):
            raise ValueError(f"Fit segment runs past the end of {fit_cfg['source_edf']}")
        segment = raw.copy().crop(tmin=start, tmax=end, include_tmax=False)
        segments.append(segment)
        used_segments.append(
            {
                "group_id": group,
                "source_edf": fit_cfg["source_edf"],
                "start_seconds": start,
                "duration_seconds": fit_cfg["duration"],
            }
        )
        del raw

    ica, fit_raw = fit_training_fold_ica(
        segments,
        random_state=random_state,
        n_components=0.99,
        decim=3,
    )
    model_dir = output_root / "ica_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    ica_path = model_dir / f"{fold_id}-ica.fif"
    review_data_path = model_dir / f"{fold_id}-training-fit_raw.fif"
    ica.save(ica_path, overwrite=True, verbose="ERROR")
    fit_raw.save(
        review_data_path,
        overwrite=True,
        fmt="single",
        split_size="2GB",
        verbose="ERROR",
    )
    with (model_dir / f"{fold_id}-fit_info.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "fold_id": fold_id,
                "train_groups": fold["train"],
                "validation_groups_not_used_for_fit": fold["validation"],
                "outer_test_groups_not_used_for_fit": fold["outer_test"],
                "method": "infomax_extended",
                "n_components_setting": 0.99,
                "n_components_fitted": int(ica.n_components_),
                "random_state": random_state,
                "highpass_hz_for_fit": 1.0,
                "fit_segments": used_segments,
            },
            f,
            indent=2,
        )
    print(f"Saved fold model: {ica_path}")
    print(f"Training-only review data: {review_data_path}")


def apply_stage(
    fold: dict,
    records: dict[tuple[str, str], dict],
    output_root: Path,
    review_path: Path,
    *,
    channel_order: list[str],
    verify_only: bool = False,
) -> None:
    fold_id = fold["fold_id"]
    model_path = output_root / "ica_models" / f"{fold_id}-ica.fif"
    if not model_path.is_file():
        raise FileNotFoundError(f"Fit the model first: {model_path}")
    ica = mne.preprocessing.read_ica(model_path, verbose="ERROR")
    exclusions = read_review_exclusions(review_path, fold_id, ica.n_components_)
    ica.exclude = exclusions
    roles = fold_groups(fold)

    manifest_path = output_root / (f"{fold_id}_ica_verified.csv" if verify_only else f"{fold_id}_ica_manifest.csv")
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        selected = sorted(
            (key, row) for key, row in records.items() if key[0] in roles
        )
        if not selected:
            raise FileNotFoundError("No processed no-ICA EDFs were found for this fold")

        for number, ((group, source_edf), row) in enumerate(selected, start=1):
            input_path = output_root / row["output_fif"]
            if not input_path.is_file():
                raise FileNotFoundError(f"Missing no-ICA recording: {input_path}")
            relative = Path(source_edf)
            destination = (
                output_root
                / "ica"
                / fold_id
                / group
                / relative.parent
                / f"{relative.stem}_raw.fif"
            )
            if not verify_only:
                destination.parent.mkdir(parents=True, exist_ok=True)
            print(f"[{number}/{len(selected)}] {fold_id}: {group}")
            raw = mne.io.read_raw_fif(input_path, preload=True, verbose="ERROR")
            if raw.ch_names != channel_order:
                raise ValueError(f"{input_path}: channels do not match configs/base.yaml")
            cleaned = apply_fold_ica(raw, ica, exclusions)
            import numpy as np
            if not np.isfinite(cleaned.get_data()).all():
                raise ValueError(f"{fold_id}: non-finite transformed signal in group {group}")
            if not verify_only:
                cleaned.save(
                    destination,
                    overwrite=True,
                    fmt="single",
                    split_size="2GB",
                    verbose="ERROR",
                )
            writer.writerow(
                {
                    "fold_id": fold_id,
                    "group_id": group,
                    "split": roles[group],
                    "source_edf": source_edf,
                    "input_no_ica_fif": row["output_fif"],
                    "output_ica_fif": "" if verify_only else str(destination.relative_to(output_root)),
                    "sampling_rate_hz": float(cleaned.info["sfreq"]),
                    "channel_count": len(cleaned.ch_names),
                    "duration_seconds": cleaned.n_times / float(cleaned.info["sfreq"]),
                }
            )
            f.flush()
            del raw, cleaned
    print(f"Saved ICA verification index: {manifest_path}" if verify_only else f"Saved ICA branch and index: {manifest_path}")
    if not exclusions:
        print("No components were marked for exclusion; all ICA components were retained.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["fit", "apply"], required=True)
    parser.add_argument("--fold", choices=["fold_1", "fold_2", "fold_3"], default=None)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "data" / "processed" / "chbmit_preprocessing")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "base.yaml")
    parser.add_argument(
        "--splits",
        type=Path,
        default=REPO_ROOT / "configs" / "splits" / "outer_inner_folds.json",
    )
    parser.add_argument(
        "--fit-segments",
        type=Path,
        default=REPO_ROOT / "data" / "ica_fit_segments.csv",
    )
    parser.add_argument(
        "--component-review",
        type=Path,
        default=REPO_ROOT / "data" / "ica_component_review.csv",
    )
    parser.add_argument("--verify-only", action="store_true", help="Apply and verify each recording without storing duplicate FIF files; apply again when loading for training.")
    parser.add_argument("--review-confirmed", action="store_true", help="Confirm manual review of the selected fold(s), including when no components are excluded.")
    args = parser.parse_args()
    if args.stage == "apply" and not args.review_confirmed:
        parser.error("Apply requires --review-confirmed after manual training-only review")

    config, split_manifest = load_config_and_splits(args.config, args.splits)
    output_root = args.output_root.resolve()
    records = load_no_ica_manifest(output_root)
    folds = split_manifest["fold_design"]["folds"]
    if args.fold:
        folds = [fold for fold in folds if fold["fold_id"] == args.fold]
    if not folds:
        raise ValueError(f"No matching folds found for {args.fold}")
    channel_order = config["data"]["channel_order"]
    random_state = int(config["seed"])

    if args.stage == "fit":
        fits = read_fit_segments(args.fit_segments)
        for fold in folds:
            fit_stage(
                fold,
                fits,
                records,
                output_root,
                channel_order=channel_order,
                random_state=random_state,
            )
        ensure_review_table(args.component_review)
        print(
            f"Review ICA using only the saved training fit data, then record clear "
            f"ocular/muscle exclusions in {args.component_review}."
        )
    else:
        for fold in folds:
            apply_stage(
                fold,
                records,
                output_root,
                args.component_review,
                channel_order=channel_order,
                verify_only=args.verify_only,
            )


if __name__ == "__main__":
    main()
