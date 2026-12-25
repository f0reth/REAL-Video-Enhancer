import torch

from ..TorchUtils import TorchUtils


class InferenceSceneChangeDetectEfficientNet:
    """Detect scene changes with a TorchScript EfficientNet."""

    def __init__(self, threshold, model_path, model_dtype="float32", model_device="cpu"):
        self.threshold = threshold * 0.1
        self.model = torch.jit.load(model_path, map_location=TorchUtils.handle_device(model_device))
        self.model.to(dtype=TorchUtils.handle_precision(model_dtype)).eval()

    @torch.inference_mode()
    def __call__(self, frame_0: torch.Tensor, frame_1: torch.Tensor) -> bool:
        """Compare two (C, H, W) frames with values in [0, 1]."""
        output = self.model(torch.cat((frame_0, frame_1), dim=0))
        return output[0][0] > self.threshold
