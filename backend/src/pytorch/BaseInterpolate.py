import logging
from abc import ABC, abstractmethod
from typing import Generator

import torch

from ..utils.Frame import Frame
from ..utils.SSIM import SSIM

torch.set_float32_matmul_precision("medium")
torch.set_grad_enabled(False)
# Every frame has the same size, so tuned convolution algorithms pay off.
torch.backends.cudnn.benchmark = True
logging.basicConfig(level=logging.INFO)


class DynamicScale:
    def __init__(self, possible_values: dict, CompareNet: SSIM):
        self.possible_values = possible_values
        self.CompareNet = CompareNet

    @torch.inference_mode()
    def dynamicScaleCalculation(self, frame0, frame1):
        ssim: torch.Tensor = self.CompareNet(frame0, frame1)
        closest_value = min(self.possible_values, key=lambda v: abs(ssim.item() - v))
        return self.possible_values[closest_value]


class BaseInterpolate(ABC):
    @abstractmethod
    def __call__(self, img1: Frame, transition: bool = False) -> Generator[Frame, None, None]:
        """Yield the frames between the previous call's frame and img1."""
