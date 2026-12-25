import gc
import math
import os
import sys

import torch
import torch.nn.functional as F

from ..utils.Frame import Frame
from ..utils.Util import log
from .TorchUtils import TorchUtils
from .UpscaleModelWrapper import UpscaleModelWrapper


class UpscalePytorch:
    """Upscale or restore frames with PyTorch or TensorRT, optionally in tiles."""

    @torch.inference_mode()
    def __init__(
        self,
        modelPath: str,
        device="auto",
        tile_pad: int = 10,
        precision: str = "auto",
        width: int = 1920,
        height: int = 1080,
        tilesize: int = 0,
        backend: str = "pytorch",
        gpu_id: int = 0,
        hdr_mode: bool = False,
        trt_optimization_level: int = 3,
        trt_static_shape: bool = False,

    ):
        self.torchUtils = TorchUtils(width=width, height=height,hdr_mode=hdr_mode,device_type=device)
        device = self.torchUtils.handle_device(device, gpu_id=gpu_id)
        self.dtype = self.torchUtils.handle_precision(precision)
        self.tile_pad = tile_pad
        self.device = device
        self.videoWidth = width
        self.videoHeight = height
        self.tilesize = tilesize
        self.modelPath = modelPath
        self.backend = backend

        self.trt_optimization_level = trt_optimization_level
        self.hdr_mode = hdr_mode

        self.trt_static_shape = trt_static_shape

        # streams
        self.stream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self.f2tstream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self.prepareStream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self._load()

    @torch.inference_mode()
    def _load(self):

        if self.videoWidth > 1920 or self.videoHeight > 1920 and not self.trt_static_shape:
            log("The video resolution is very large for TensorRT dynamic shape and will use a lot of VRAM, falling back to static shape")
            self.trt_static_shape = True

        if self.videoWidth < 128 or self.videoHeight < 128 and not self.trt_static_shape:
            log("The video resolution is too small for TensorRT dynamic shape, falling back to static shape")
            self.trt_static_shape = True


        with self.torchUtils.run_stream(self.prepareStream):
            self.upscale_model_wrapper = UpscaleModelWrapper(
                model_path=self.modelPath,
                device=self.device,
                precision=self.dtype
            )
            self.dtype = self.upscale_model_wrapper.get_precision()
            self.scale = self.upscale_model_wrapper.get_scale()

            modulo = 1
            self.pad_w = self.videoWidth
            self.pad_h = self.videoHeight
            if self.tilesize > 0:
                modulo = {1: 4, 2: 2}.get(self.scale, 1)
                tile = self.tilesize + 2 * self.tile_pad
                self.pad_w = math.ceil(min(tile, self.videoWidth) / modulo) * modulo
                self.pad_h = math.ceil(min(tile, self.videoHeight) / modulo) * modulo

            if self.backend == "tensorrt":
                self._load_tensorrt(modulo)

        self.torchUtils.clear_cache()
        self.torchUtils.sync_all_streams()

    def _load_tensorrt(self, modulo: int):
        """Replace the model with its TensorRT engine, building the engine if needed."""
        from .TensorRTHandler import TorchTensorRTHandler

        trtHandler = TorchTensorRTHandler(
            model_parent_path=os.path.dirname(self.modelPath),
            trt_optimization_level=self.trt_optimization_level,
        )
        example_inputs = (self.upscale_model_wrapper.get_dummy_input(self.pad_w, self.pad_h),)
        min_shape, opt_shape, max_shape = (
            [math.ceil(size / modulo) * modulo for size in shape]
            for shape in ((128, 128), (1920, 1080), (1920, 1920))
        )
        base_name = (
            f"{os.path.basename(self.modelPath)}"
            f"_{'fp16' if self.dtype == torch.float16 else 'fp32'}"
            f"_{torch.cuda.get_device_name(self.device)}"
            f"_trt-{trtHandler.tensorrt_version}"
            f"_torch_tensorrt-{trtHandler.torch_tensorrt_version}"
            f"_opt-{self.trt_optimization_level}"
        )
        static_name = f"{base_name}_{self.pad_w}x{self.pad_h}.engine"
        dynamic_name = (
            f"{base_name}_min-{min_shape[0]}x{min_shape[1]}"
            f"_opt-{opt_shape[0]}x{opt_shape[1]}"
            f"_max-{max_shape[0]}x{max_shape[1]}.engine"
        )

        def ensure_engine(name, dynamic_shapes=None):
            if trtHandler.check_engine_exists(name):
                return
            engine = trtHandler.build_engine(
                self.upscale_model_wrapper.get_model(),
                self.dtype,
                self.device,
                example_inputs=example_inputs,
                trt_engine_name=name,
                dynamic_shapes=dynamic_shapes,
            )
            trtHandler.save_engine(engine, name, example_inputs=example_inputs)

        engine_name = static_name
        if not self.trt_static_shape:
            # The shapes above are (width, height).
            dimensions = {
                axis: torch.export.Dim(name, min=min_shape[i] // modulo, max=max_shape[i] // modulo) * modulo
                for axis, name, i in ((2, "height", 1), (3, "width", 0))
            }
            try:
                ensure_engine(dynamic_name, {"x": dimensions})
                engine_name = dynamic_name
            except Exception as e:
                print(f"ERROR: building TensorRT engine with dynamic shapes, trying without: {e}", file=sys.stderr)
        if engine_name == static_name:
            try:
                ensure_engine(static_name)
            except Exception as e:
                raise RuntimeError(f"Failed to build TensorRT engine: {e}") from e
        self.upscale_model_wrapper.set_engine(trtHandler.load_engine(trt_engine_name=engine_name))

    @torch.inference_mode()
    def hotUnload(self):
        self.upscale_model_wrapper = None
        gc.collect()
        self.torchUtils.clear_cache()

    @torch.inference_mode()
    def hotReload(self):
        self._load()

    @torch.inference_mode()
    def __call__(self, image: Frame) -> Frame:
        dtype = image.dtype
        gpu_id = image.gpu_id
        device = image.device
        with self.torchUtils.run_stream(self.f2tstream):
            image_tensor = image.get_frame_tensor()
        self.torchUtils.sync_stream(self.f2tstream)

        with self.torchUtils.run_stream(self.stream):
            if self.tilesize == 0:
                output = self.upscale_model_wrapper(image_tensor.to(self.dtype))
            else:
                output = self.renderTiledImage(image_tensor)

            retFrame = Frame(self.backend, self.videoWidth * self.scale, self.videoHeight * self.scale, device=device, gpu_id=gpu_id, hdr_mode=self.hdr_mode, dtype=dtype)

            # Later models expect the frame's own precision.
            retFrame.set_frame_tensor(output.to(image_tensor.dtype))

        self.torchUtils.sync_stream(self.stream)
        return retFrame

    def getScale(self):
        return self.upscale_model_wrapper.get_scale()

    @torch.inference_mode()
    def renderTiledImage(
        self,
        img: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.scale
        tile = self.tilesize
        tile_pad = self.tile_pad

        batch, channel, height, width = img.shape
        output_shape = (batch, channel, height * scale, width * scale)

        # start with black image
        output = img.new_zeros(output_shape).to(device=self.device, dtype=self.dtype)

        tiles_x = math.ceil(width / tile)
        tiles_y = math.ceil(height / tile)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * tile
                ofs_y = y * tile

                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - tile_pad, 0)
                input_end_x_pad = min(input_end_x + tile_pad, width)
                input_start_y_pad = max(input_start_y - tile_pad, 0)
                input_end_y_pad = min(input_end_y + tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y

                input_tile = img[
                    :,
                    :,
                    input_start_y_pad:input_end_y_pad,
                    input_start_x_pad:input_end_x_pad,
                ].to(device=self.device, dtype=self.dtype)

                h, w = input_tile.shape[2:]
                input_tile = F.pad(
                    input_tile, (0, self.pad_w - w, 0, self.pad_h - h), "replicate"
                )

                # process tile
                output_tile = self.upscale_model_wrapper(input_tile)

                output_tile = output_tile[:, :, : h * scale, : w * scale]

                # output tile area on total image
                output_start_x = input_start_x * scale
                output_end_x = input_end_x * scale
                output_start_y = input_start_y * scale
                output_end_y = input_end_y * scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * scale
                output_end_x_tile = output_start_x_tile + input_tile_width * scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * scale
                output_end_y_tile = output_start_y_tile + input_tile_height * scale

                # put tile into output image
                output[
                    :, :, output_start_y:output_end_y, output_start_x:output_end_x
                ] = output_tile[
                    :,
                    :,
                    output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                ]

        return output
