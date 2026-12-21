"""Reproducible random seeding for Python, NumPy, and PyTorch."""

import os

# Must be set before CUDA is initialized; import this module before using torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> torch.Generator:
    """Seed common RNGs and return a seeded DataLoader generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside each PyTorch DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def environment_metadata() -> dict:
    """Capture runtime details without recording local paths or patient data."""
    import hashlib
    import importlib.metadata
    from pathlib import Path
    import platform
    import subprocess

    versions = {}
    for package in ("torch", "torcheeg", "mne", "numpy", "pandas", "scipy", "scikit-learn", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    root = Path(__file__).resolve().parents[2]
    files = (
        "scripts/prepare_window_loaders.py",
        "src/preprocessing/window_dataset.py",
        "src/preprocessing/window_pipeline.py",
        "src/preprocessing/split_validation.py",
        "src/utils/reproducibility.py",
        "configs/base.yaml",
        "configs/splits/outer_inner_folds.json",
        "configs/splits/fold_assignments.csv",
        "requirements.txt",
    )
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    return {
        "source_sha256": hashes,
        "python": platform.python_version(), "dependencies": versions,
        "platform": platform.system(), "machine": platform.machine(),
        "processor": platform.processor(), "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "code_revision": revision,
        "working_tree_dirty": dirty,
    }
