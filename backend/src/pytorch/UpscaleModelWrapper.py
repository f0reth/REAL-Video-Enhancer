import torch

from ..utils.Util import log
from .spandrel import ImageModelDescriptor, ModelLoader, UnsupportedModelError
from .TorchUtils import TorchUtils
from .VSRArchs.AnimeSR.animesr_arch import AnimeSR
from .VSRArchs.AnimeSR.vsr_inference_helper import AnimeSRInferenceHelper
from .VSRArchs.TSPAN.tspan import TemporalSPAN
from .VSRArchs.TSPAN.vsr_inference_helper import TemporalSPANInferenceHelper


class UpscaleModelWrapper:
    """Load a spandrel, AnimeSR or TemporalSPAN model behind one inference call."""

    def __init__(self, model_path: str, device: torch.device, precision: torch.dtype):
        self.__model_path = model_path
        self.__device = device
        self.__helper_class = None  # wraps video models that need several frames
        self.__load_model()
        self.__set_precision(precision)
        self.__test_model_precision()

    def __set_precision(self, precision: torch.dtype):
        self.__precision = precision
        self.__model.to(self.__device, dtype=precision)
        # Also drops frames that a video model's helper cached at another precision.
        self.set_engine(self.__model)

    def get_model(self):
        return self.__model

    def get_precision(self) -> torch.dtype:
        """The precision in use: float32 if the model does not support the requested one."""
        return self.__precision

    def get_scale(self):
        return self.__scale

    def set_engine(self, engine):
        """Run inference with the given module: the loaded model or its TensorRT engine."""
        self.inference_helper = (
            self.__helper_class(model=engine, scale=self.__scale) if self.__helper_class else engine
        )

    @torch.inference_mode()
    def __test_inference(self):
        test_input = torch.randn(1, 3, 64, 64).to(self.__device, dtype=self.__precision)
        # Restore the weights afterwards: SPAN modifies its state dict during inference.
        self.inference_helper(test_input)
        self.inference_helper(test_input)
        self.__model.load_state_dict(self.inference_helper.state_dict())
        TorchUtils.clear_cache()

    def __test_model_precision(self):
        try:
            self.__test_inference()
        except Exception as e:
            log(f"Model precision {self.__precision} not supported, falling back to float32: {e}")
            self.__set_precision(torch.float32)
            self.__test_inference()

    def get_dummy_input(self, width: int, height: int) -> torch.Tensor:
        return torch.zeros([*self.__leading_dimensions, 3, height, width], dtype=self.__precision, device=self.__device)

    @torch.inference_mode()
    def __load_model(self):
        try:
            descriptor = ModelLoader().load_from_file(self.__model_path)
            assert isinstance(descriptor, ImageModelDescriptor)
            self.__model = descriptor.model
            self.__scale = descriptor.scale
            self.__leading_dimensions = [1]
            return
        except UnsupportedModelError:
            state_dict = torch.load(self.__model_path, map_location=self.__device)
        try:
            self.__model = AnimeSR()
            self.__model.load_state_dict(state_dict)
            self.__scale = 4
            self.__leading_dimensions = [3]
            self.__helper_class = AnimeSRInferenceHelper
            return
        except Exception:
            pass
        try:
            self.__scale = 2
            self.__model = TemporalSPAN(upscale=self.__scale)
            self.__model.load_state_dict(state_dict["params_ema"], strict=False)
            self.__leading_dimensions = [1, 5]
            self.__helper_class = TemporalSPANInferenceHelper
        except Exception as e:
            log(f"Model at {self.__model_path} is not supported: {e}")
            raise

    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        # The caller copies into an owning Frame (or the tiled output buffer).
        return self.inference_helper(frame)
