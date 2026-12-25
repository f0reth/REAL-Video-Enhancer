import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from backend.src.pytorch import UpscaleModelWrapper as wrapper_module
from backend.src.pytorch.InterpolateArchs.RIFE.rife425IFNET import Head, IFNet
from backend.src.pytorch.InterpolateRIFE import InterpolateRifeTorch
from backend.src.pytorch.UpscaleTorch import UpscalePytorch
from backend.src.utils import Frame as frame_module
from backend.src.utils.Frame import Frame


class Float32OnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        if x.dtype != torch.float32:
            raise RuntimeError("float32 only")
        return x * self.weight


class PrecisionFallbackTests(unittest.TestCase):
    def test_unsupported_float16_model_runs_in_float32(self):
        class Descriptor(SimpleNamespace):
            pass

        def load(*_):
            return Descriptor(model=Float32OnlyModel(), scale=1)

        # Frame initializes its conversion settings only once per process.
        with patch.object(frame_module, "_torch_utils", None), \
                patch.object(wrapper_module, "ImageModelDescriptor", Descriptor), \
                patch.object(wrapper_module.ModelLoader, "load_from_file", load):
            for tilesize in (0, 32):
                with self.subTest(tilesize=tilesize):
                    upscale = UpscalePytorch("model.pth", device="cpu", precision="float16", width=64, height=48,
                                             tilesize=tilesize)
                    self.assertEqual(upscale.dtype, torch.float32)  # also selects the TensorRT engine precision
                    pixels = bytes(i % 256 for i in range(64 * 48 * 3))
                    frame = Frame("pytorch", 64, 48, "cpu", 0, False, "float16").set_frame_bytes(pixels)
                    output = upscale(frame)
                    self.assertEqual(output.get_frame_tensor().dtype, torch.float16)
                    self.assertEqual(output.get_frame_bytes().tobytes(), pixels)


class FakeTensorRTHandler:
    tensorrt_version = torch_tensorrt_version = "test"
    engines = set()
    fail_on = None

    def __init__(self, **_):
        pass

    def check_engine_exists(self, name):
        return name in self.engines

    def build_engine(self, *_, trt_engine_name, **__):
        if self.fail_on and trt_engine_name.endswith(self.fail_on):
            raise RuntimeError("build failed")
        return trt_engine_name

    def save_engine(self, engine, name, _):
        self.engines.add(name)

    def load_engine(self, name):
        if name not in self.engines:
            raise FileNotFoundError(name)
        return name


class RIFEEngineTests(unittest.TestCase):
    def test_rerun_builds_only_the_missing_engine(self):
        state = {f"module.{k}": v for k, v in IFNet(scale=1, ensemble=False).state_dict().items()}
        state |= {f"module.encode.{k}": v for k, v in Head().state_dict().items()}
        handler_module = SimpleNamespace(TorchTensorRTHandler=FakeTensorRTHandler)
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict("sys.modules", {"backend.src.pytorch.TensorRTHandler": handler_module}), \
                patch("backend.src.pytorch.InterpolateRIFE.ArchDetect") as detect, \
                patch("torch.cuda.get_device_name", return_value="gpu"), \
                patch.object(FakeTensorRTHandler, "engines", set()) as engines:
            detect.return_value.getArchName.return_value = "rife425"
            path = Path(directory) / "rife.pkl"
            torch.save(state, path)

            def load():
                return InterpolateRifeTorch(str(path), width=128, height=128, device="cpu", dtype="float32",
                                            backend="tensorrt", trt_static_shape=True)

            with patch.object(FakeTensorRTHandler, "fail_on", "_encode"), self.assertRaisesRegex(RuntimeError, "build"):
                load()
            self.assertEqual(len(engines), 1)
            with patch.object(FakeTensorRTHandler, "build_engine", autospec=True,
                              side_effect=FakeTensorRTHandler.build_engine) as build:
                load()
            self.assertEqual([call.kwargs["trt_engine_name"][-7:] for call in build.call_args_list], ["_encode"])
            self.assertEqual(len(engines), 2)


if __name__ == "__main__":
    unittest.main()
