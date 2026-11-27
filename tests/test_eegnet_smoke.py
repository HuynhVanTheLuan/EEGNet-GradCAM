import unittest

try:
    import torch
    from torcheeg.models import EEGNet
except ImportError:
    torch = None
    EEGNet = None


@unittest.skipIf(torch is None or EEGNet is None, "requires torch and torcheeg")
class EEGNetSmokeTests(unittest.TestCase):
    def test_torcheeg_eegnet_accepts_requested_fake_tensor(self):
        model = EEGNet(num_electrodes=18, chunk_size=1024, num_classes=2)
        fake_input = torch.randn(2, 18, 1024)
        output = model(fake_input.unsqueeze(1))
        self.assertEqual(tuple(output.shape), (2, 2))
        self.assertTrue(torch.isfinite(output).all().item())
