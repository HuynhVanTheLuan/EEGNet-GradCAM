"""Grad-CAM hook helpers for TorchEEG EEGNet layers."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

EEGNET_TARGET_LAYER_PATHS = {
    "temporal_conv": "block1.0",
    "temporal_bn": "block1.1",
    "spatial_conv": "block1.2",
    "final_conv": "block2.1",
    "final_bn": "block2.2",
}


@dataclass(frozen=True)
class GradCAMOutput:
    """Captured logits, activations, gradients, and normalized CAM heatmap."""

    logits: torch.Tensor
    activations: torch.Tensor
    gradients: torch.Tensor
    cam: torch.Tensor


def resolve_eegnet_target_layer(model: nn.Module, target: str) -> nn.Module:
    """Resolve a semantic layer name or dotted module path on EEGNet."""
    module_path = EEGNET_TARGET_LAYER_PATHS.get(target, target)
    module: nn.Module = model
    for attr in module_path.split("."):
        if attr.isdigit():
            module = module[int(attr)]  # type: ignore[index]
        elif hasattr(module, attr):
            module = getattr(module, attr)
        else:
            raise KeyError(f"Unknown EEGNet layer path: {module_path!r}")
    return module


def compute_eegnet_gradcam(
    model: nn.Module,
    inputs: torch.Tensor,
    target: str = "temporal_conv",
    target_class: int = 1,
) -> GradCAMOutput:
    """Run one forward/backward pass with registered hooks and return Grad-CAM.

    Accepts tensors shaped ``(B, C, T)`` or ``(B, 1, C, T)``. Hooks are always
    removed in a ``finally`` block.
    """
    if inputs.ndim == 3:
        model_inputs = inputs.unsqueeze(1)
    elif inputs.ndim == 4:
        model_inputs = inputs
    else:
        raise ValueError(f"Expected 3D or 4D input tensor, got shape {tuple(inputs.shape)}")

    layer = resolve_eegnet_target_layer(model, target)
    captured_activations: list[torch.Tensor] = []
    captured_gradients: list[torch.Tensor] = []

    def _forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        captured_activations.append(out.detach())
        if out.requires_grad:
            out.register_hook(lambda grad: captured_gradients.append(grad.detach()))

    fwd_handle = layer.register_forward_hook(_forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(model_inputs)
        score = logits[:, target_class].sum()
        score.backward()
    finally:
        fwd_handle.remove()

    if not captured_activations or not captured_gradients:
        raise RuntimeError(f"Hooks on layer {target!r} did not capture activations and gradients")

    activations = captured_activations[0]
    gradients = captured_gradients[0]
    weights = gradients.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((weights * activations).sum(dim=1))
    cam_max = cam.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    cam = cam / cam_max

    return GradCAMOutput(
        logits=logits.detach(),
        activations=activations,
        gradients=gradients,
        cam=cam,
    )
