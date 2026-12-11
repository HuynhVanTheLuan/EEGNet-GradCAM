"""Explainability utilities (Grad-CAM hooks for EEGNet)."""

from src.explainability.gradcam import (
    GradCAMOutput,
    compute_eegnet_gradcam,
    resolve_eegnet_target_layer,
)

__all__ = ["GradCAMOutput", "compute_eegnet_gradcam", "resolve_eegnet_target_layer"]
