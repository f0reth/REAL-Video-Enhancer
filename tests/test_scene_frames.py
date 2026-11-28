import unittest
import numpy as np

from backend.src.utils.Frame import Frame
from backend.src.utils.SceneDetect import PySceneDetect


class SceneFrameTests(unittest.TestCase):
    def frame(self, values, hdr=False):
        return Frame('ncnn', values.shape[1], values.shape[0], 'cpu', 0, hdr, 'float32').set_frame_np(values)

    def test_normalized_inference_output_is_uint8_for_scene_detection(self):
        for dtype in (np.float16, np.float32):
            for hdr in (False, True):
                values = np.full((16, 16, 3), 0.5, dtype=dtype)
                frame = self.frame(values, hdr)
                image = frame.get_np_sdr()
                self.assertEqual(image.dtype, np.uint8)
                self.assertTrue(np.all(image == 128))
                np.testing.assert_array_equal(frame.get_frame_np(), values)
                detector = PySceneDetect()
                detector.sceneDetect(frame)
                detector.sceneDetect(frame)

    def test_integer_sdr_and_hdr(self):
        for dtype, maximum, hdr in ((np.uint8, 255, False), (np.uint16, 65535, True)):
            frame = self.frame(np.full((4, 4, 3), maximum, dtype=dtype), hdr)
            np.testing.assert_array_equal(frame.get_np_sdr(), np.full((4, 4, 3), 255, dtype=np.uint8))
