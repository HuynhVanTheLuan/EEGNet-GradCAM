"""Build reproducible fold-specific loaders from the locked patient manifests."""

import csv
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.preprocessing.split_validation import load_and_validate
from src.preprocessing.window_dataset import (
    EEGWindowDataset, fit_channel_stats, load_recordings, training_fingerprint,
    window_labels,
)
from src.utils.reproducibility import seed_worker


def load_project(root: Path):
    config_path = root / "configs/base.yaml"
    split_path = root / "configs/splits/outer_inner_folds.json"
    load_and_validate(config_path, split_path, root / "configs/splits/fold_assignments.csv")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    return config, splits


def fold_ica(processed: Path, review: Path, fold: dict):
    """Load a reviewed training-fold ICA and identify its exact parameters."""
    fold_id = fold["fold_id"]
    directory = processed / "ica_models"
    model = directory / f"{fold_id}-ica.fif"
    info = json.loads((directory / f"{fold_id}-fit_info.json").read_text(encoding="utf-8"))
    if info["fold_id"] != fold_id or set(info["train_groups"]) != set(fold["train"]):
        raise ValueError("ICA training groups do not match the locked fold")
    ica = mne.preprocessing.read_ica(model, verbose="ERROR")
    exclusions = []
    with review.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fold_id"] != fold_id:
                continue
            index = int(row["component_index"])
            if (not 0 <= index < ica.n_components_ or
                    row["artifact_class"].strip().lower() not in {"ocular", "muscle"}
                    or not row["reason"].strip()):
                raise ValueError("Invalid ICA component review")
            exclusions.append(index)
    ica.exclude = sorted(set(exclusions))
    digest = hashlib.sha256()
    with model.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(json.dumps(ica.exclude).encode())
    return ica, digest.hexdigest()


def split_records(records, fold):
    roles = {group: role for role in ("train", "validation", "outer_test")
             for group in fold[role]}
    if set(r.group for r in records) != set(roles):
        raise ValueError("Recording groups do not match the locked fold")
    return {role: [r for r in records if roles[r.group] == role]
            for role in ("train", "validation", "outer_test")}


def window_settings(config):
    data = config["data"]
    if (data["sampling_rate_hz"] != 256 or data["window_seconds"] != 4
            or data["train_stride_seconds"] != {"non_seizure": 0.5, "seizure": 0.5}
            or data["evaluation_stride_seconds"] != 0.5
            or data["seizure_window_min_overlap"] != 0.5):
        raise ValueError("Window settings differ from the locked protocol")
    return dict(window=1024, stride=128, min_overlap=0.5)


def summarize(records):
    result = {"recordings": len(records), "patients": len({r.group for r in records}),
              "windows": 0, "seizure_windows": 0}
    for record in records:
        starts, labels = window_labels(record.samples, record.events)
        result["windows"] += len(starts)
        result["seizure_windows"] += int(np.sum(labels))
    result["background_windows"] = result["windows"] - result["seizure_windows"]
    return result


def prepare_stats(records, fold, channels, variant, *, ica=None, signature=""):
    if variant not in {"no_ica", "ica"} or (variant == "ica") != (ica is not None):
        raise ValueError("ICA transform must match the requested variant")
    groups = split_records(records, fold)
    stats = fit_channel_stats(groups["train"], channels, variant=variant,
                              ica=ica, ica_signature=signature)
    stats.update(fold_id=fold["fold_id"], train_groups=sorted(fold["train"]),
                 ica_signature=signature)
    return stats


def make_loaders(records, fold, config, stats, *, variant="no_ica", ica=None,
                 signature="", batch_size=64, num_workers=0):
    if variant not in {"no_ica", "ica"}:
        raise ValueError("Unknown preprocessing variant")
    channels = config["data"]["channel_order"]
    settings = window_settings(config)
    groups = split_records(records, fold)
    expected = training_fingerprint(groups["train"], channels, variant, signature)
    if (stats["fold_id"] != fold["fold_id"] or stats["variant"] != variant
            or stats["fingerprint"] != expected or stats["ica_signature"] != signature):
        raise ValueError("Normalization statistics do not match this training fold/variant")
    if (variant == "ica") != (ica is not None):
        raise ValueError("ICA transform must match the requested variant")
    loaders = {}
    for role, subset in groups.items():
        dataset = EEGWindowDataset(subset, channels, stats, ica=ica, **settings)
        generator = torch.Generator().manual_seed(int(config["seed"]))
        loaders[role] = DataLoader(dataset, batch_size=batch_size, shuffle=role == "train",
                                   num_workers=num_workers, worker_init_fn=seed_worker,
                                   generator=generator, drop_last=False)
    return loaders


def project_records(processed, inventory, annotations):
    return load_recordings(Path(processed), Path(inventory), Path(annotations))
