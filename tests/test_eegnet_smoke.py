import unittest

try:
    import torch
    from torcheeg.models import EEGNet
except ImportError:
    torch = None
    EEGNet = None

from src.explainability.gradcam import compute_eegnet_gradcam, resolve_eegnet_target_layer


@unittest.skipIf(torch is None or EEGNet is None, "requires torch and torcheeg")
class EEGNetSmokeTests(unittest.TestCase):
    def test_torcheeg_eegnet_accepts_requested_fake_tensor(self):
        model = EEGNet(num_electrodes=18, chunk_size=1024, num_classes=2)
        fake_input = torch.randn(2, 18, 1024)
        output = model(fake_input.unsqueeze(1))
        self.assertEqual(tuple(output.shape), (2, 2))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_eegnet_gradcam_hooks_temporal_conv_bn_and_final_conv(self):
        model = EEGNet(num_electrodes=18, chunk_size=1024, num_classes=2)
        model.eval()
        fake_input = torch.randn(2, 18, 1024)

        for target in ("temporal_conv", "temporal_bn", "final_conv"):
            with self.subTest(target=target):
                layer = resolve_eegnet_target_layer(model, target)
                result = compute_eegnet_gradcam(model, fake_input, target=target, target_class=1)
                self.assertEqual(tuple(result.logits.shape), (2, 2))
                self.assertEqual(result.activations.shape, result.gradients.shape)
                self.assertEqual(result.cam.ndim, 3)
                self.assertTrue(torch.isfinite(result.activations).all().item())
                self.assertTrue(torch.isfinite(result.gradients).all().item())
                self.assertTrue(torch.isfinite(result.cam).all().item())
                self.assertEqual(len(layer._forward_hooks), 0)
                self.assertEqual(len(layer._backward_hooks), 0)
