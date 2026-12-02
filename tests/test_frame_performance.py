"""Numerical and ownership regressions for the frame hot path."""
import importlib
import unittest
from unittest.mock import patch

import cv2
import numpy as np

try:
    import torch
    from backend.src.pytorch.TorchUtils import TorchUtils
except ImportError:
    torch = None

from backend.src.utils.Frame import Frame
from backend.src.utils.Util import resize_image_bytes


class ResizeTests(unittest.TestCase):
    def test_bytes_and_array_resize_match_for_sdr_and_hdr(self):
        for dtype in (np.uint8, np.uint16):
            image = np.arange(12 * 16 * 3, dtype=dtype).reshape(12, 16, 3)
            for width, height in ((8, 6), (32, 24)):
                self.assertEqual(
                    resize_image_bytes(image, 16, 12, width, height),
                    resize_image_bytes(image.tobytes(), 16, 12, width, height),
                )


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class TensorFrameTests(unittest.TestCase):
    def test_scene_conversion_matches_numpy_exactly(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        rng = np.random.default_rng(42)
        for device in devices:
            for dtype in (torch.float16, torch.float32):
                values = rng.uniform(-0.1, 1.1, (1, 3, 48, 64)).astype(np.float32)
                tensor = torch.tensor(values, device=device, dtype=dtype)
                original = tensor.clone()
                expected = (np.clip(tensor.cpu().numpy()[0].transpose(1, 2, 0)
                                    .astype(np.float32), 0, 1) * 255).round().astype(np.uint8)
                for hdr in (False, True):
                    frame = Frame('ncnn', 64, 48, device, 0, hdr, 'float32')
                    frame._tensor = tensor
                    module = importlib.import_module('backend.src.utils.Frame')
                    with patch.object(module, '_torch_utils', TorchUtils):
                        actual = frame.get_np_sdr()
                    np.testing.assert_array_equal(actual, expected)
                    self.assertTrue(torch.equal(tensor, original))

    def test_device_downscale_matches_cpu_inter_area_exactly(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        rng = np.random.default_rng(7)
        for device in devices:
            for dtype in (torch.float16, torch.float32):
                values = rng.uniform(-0.1, 1.1, (1, 3, 48, 72)).astype(np.float32)
                tensor = torch.tensor(values, device=device, dtype=dtype)
                original = tensor.clone()
                for hdr in (False, True):
                    utils = TorchUtils.__new__(TorchUtils)
                    utils.hdr_mode, utils.use_numpy = hdr, True
                    full = utils.tensor_to_frame(tensor)
                    for factor in (2, 3, 4):
                        size = (72 // factor, 48 // factor)
                        expected = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
                        actual = utils.tensor_to_frame(tensor, downscale=factor)
                        self.assertEqual(actual.dtype, full.dtype)
                        np.testing.assert_array_equal(actual, expected)
                    self.assertTrue(torch.equal(tensor, original))

    def test_resized_bytes_downscale_tensor_on_device(self):
        frame = Frame('ncnn', 8, 6, 'cpu', 0, False, 'float32')
        frame._tensor = torch.rand((1, 3, 6, 8))
        utils = TorchUtils.__new__(TorchUtils)
        utils.hdr_mode, utils.use_numpy = False, True
        module = importlib.import_module('backend.src.utils.Frame')
        with patch.object(module, '_torch_utils', utils), \
                patch.object(module, 'resize_image_bytes') as cpu_resize:
            actual = frame.get_resized_frame_bytes(4, 3)
            cpu_resize.assert_not_called()
            frame.get_resized_frame_bytes(5, 3)  # not an integer factor
            cpu_resize.assert_called_once()
        np.testing.assert_array_equal(actual, utils.tensor_to_frame(frame._tensor, downscale=2))

    def test_clone_keeps_tensor_and_is_independent(self):
        frame = Frame('ncnn', 4, 3, 'cpu', 0, False, 'float32')
        frame._tensor = torch.full((1, 3, 3, 4), 0.5)
        module = importlib.import_module('backend.src.utils.Frame')
        with patch.object(module, '_torch_utils'):
            frame._np = frame._tensor.numpy()[0].transpose(1, 2, 0)
            frame._bytes = bytes(36)
            cloned = frame.clone()
        self.assertIsNotNone(cloned._tensor)
        cloned._tensor.zero_()
        self.assertTrue(torch.all(frame._tensor == 0.5))


if __name__ == '__main__':
    unittest.main()
