import os

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16

from ..utils.Frame import Frame


def getONNXScale(modelPath: str) -> int:
    """Read the scale from a file name such as 2x_model.onnx."""
    model_name = os.path.basename(modelPath).lower()
    for i in range(100):
        if f"{i}x" in model_name or f"x{i}" in model_name:
            return i
    raise ValueError("Scale not found in model name!")


class UpscaleONNX:
    def __init__(
        self,
        modelPath: str,
        width: int = 1920,
        height: int = 1080,
        scale: int = 2,
        gpu_id: int = 0,
    ):
        self.width = width
        self.height = height
        self.scale = scale
        self.precision = np.float16

        self.input_buffer = np.empty((1, 3, self.height, self.width), dtype=self.precision)
        self.output_buffer = np.empty((1, self.height * self.scale, self.width * self.scale, 3), dtype=self.precision)

        # Pre-compute normalization factor
        self.norm_factor = np.array(1.0/255.0, dtype=self.precision)


        model = float16.convert_float_to_float16(onnx.load(modelPath), check_fp16_ready=False)
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.inference_session = ort.InferenceSession(
            model.SerializeToString(), session_options, providers=[("DmlExecutionProvider", {"device_id": gpu_id})]
        )

    def bytesToFrame(self, image: bytes) -> np.ndarray:
        temp_view = np.frombuffer(image, dtype=np.uint8)
        temp_view = temp_view.reshape(self.height, self.width, 3)

        # Use direct assignment to pre-allocated buffer
        self.input_buffer[0] = np.transpose(temp_view, (2, 0, 1))

        # In-place normalization
        self.input_buffer *= self.norm_factor

        return self.input_buffer

    def renderTensor(self, image_as_np_array: np.ndarray) -> np.ndarray:
        onnx_input = {self.inference_session.get_inputs()[0].name: image_as_np_array}
        onnx_output = self.inference_session.run(None, onnx_input)[0]
        return onnx_output

    def frameToBytes(self, image: np.ndarray) -> bytes:


        self.output_buffer[0] = image.clip(0, 1).squeeze().transpose(1, 2, 0)
        self.output_buffer[0] /= self.norm_factor
        image = self.output_buffer[0].astype(np.uint8).reshape(self.height* self.scale, self.width*self.scale, 3)
        return np.ascontiguousarray(image).tobytes()

    def hotUnload(self):
        """Nothing to free: DirectML builds no engines while other models load."""

    def hotReload(self):
        pass

    def __call__(self, image: Frame) -> Frame:
        output = self.renderTensor(self.bytesToFrame(image.get_frame_bytes()))
        upscaled = Frame(image.backend, self.width * self.scale, self.height * self.scale, image.device,
                         gpu_id=image.gpu_id, hdr_mode=image.hdr_mode, dtype=image.dtype)
        return upscaled.set_frame_bytes(self.frameToBytes(output))
