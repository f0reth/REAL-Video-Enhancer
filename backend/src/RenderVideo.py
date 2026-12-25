"""Run one video through inference and FFmpeg."""
import math
import os
import signal
import subprocess
from queue import Empty, Queue
from threading import Thread

from ..cancellation import RenderCancelled
from .FFmpeg import InformationWriteOut
from .FFmpegBuffers import FFmpegRead, FFmpegWrite, MPVOutput
from .utils.BorderDetect import BorderDetect
from .utils.SceneDetect import SceneDetect
from .utils.Util import log
from .utils.VideoInfo import OpenCVInfo


class Render:
    """Run one video through inference and FFmpeg, propagating worker failures."""

    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        # backend settings
        backend="pytorch",
        device="auto",
        precision="float16",
        pytorch_gpu_id: int = 0,
        ncnn_gpu_id: int = 0,
        cwd: str | None = None,
        # model settings
        upscaleModel=None,
        interpolateModel=None,
        interpolateFactor: int = 1,
        extraRestorationModels=None,
        sceneDetectModel: str = None,
        tile_size=None,
        # ffmpeg settings
        ffmpeg_path: str = "ffmpeg",
        start_time=None,
        end_time=None,
        encoder_args: list[str] | None = None,
        output_args: list[str] | None = None,
        pixelFormat: str = "yuv420p",
        benchmark: bool = False,
        overwrite: bool = False,
        crf: str = "18",
        video_encoder_preset: str = "libx264",
        audio_encoder_preset: str = "aac",
        subtitle_encoder_preset: str = "srt",
        audio_bitrate: str = "192k",
        border_detect: bool = False,
        hdr_mode: bool = False,
        merge_subtitles: bool = True,
        # misc
        sceneDetectMethod: str = "pyscenedetect",
        sceneDetectSensitivity: float = 3.0,
        trt_optimization_level: int = 3,
        trt_dynamic_shapes: bool = False,
        override_upscale_scale: int | None = None,
        UHD_mode: bool = False,
        slomo_mode: bool = False,
        dynamic_scaled_optical_flow: bool = False,
        ensemble: bool = False,
        output_to_mpv: bool = False,
    ):
        self.inputFile = inputFile
        self.backend = backend
        self.uses_torch = backend in ("pytorch", "tensorrt")
        self.upscaleModel = upscaleModel
        self.interpolateModel = interpolateModel
        self.tilesize = tile_size
        self.device = device
        self.precision = precision
        self.interpolateFactor = interpolateFactor
        self.ceilInterpolateFactor = math.ceil(interpolateFactor)
        # Last timestep of each frame pair; NCNN and GMFSS advance their caches on it.
        self.maxTimestep = (interpolateFactor - 1) / interpolateFactor
        self.interpolateOption = None
        self.upscaleOption = None
        self.sceneDetectModelPath = sceneDetectModel
        self.sceneDetectMethod = sceneDetectMethod
        self.sceneDetectSensitivity = sceneDetectSensitivity
        self.trt_optimization_level = trt_optimization_level
        self.trt_dynamic_shapes = trt_dynamic_shapes
        self.UHD_mode = UHD_mode
        self.dynamic_scaled_optical_flow = dynamic_scaled_optical_flow
        self.ensemble = ensemble
        self.pytorch_gpu_id = pytorch_gpu_id
        self.ncnn_gpu_id = ncnn_gpu_id
        self.gpu_id = pytorch_gpu_id if self.uses_torch else ncnn_gpu_id
        self.hdr_mode = hdr_mode

        videoInfo = OpenCVInfo(input_file=inputFile, start_time=start_time, end_time=end_time, ffmpeg_path=ffmpeg_path)
        if not videoInfo.is_valid_video():
            raise ValueError("Input video is not valid!")
        if start_time is None:
            start_time = 0
        if end_time is None:
            end_time = videoInfo.get_duration_seconds() + start_time
        if end_time <= start_time:
            raise ValueError("Selected time range is outside the input video")

        # Models are built for the cropped size, so borders must be detected first.
        self.width, self.height = videoInfo.get_width_x_height()
        borderX = borderY = 0
        if border_detect:
            log("Detecting borders")
            self.width, self.height, borderX, borderY = BorderDetect(inputFile, ffmpeg_path).getBorders()
            log(f"Detected borders: Width,Height:{self.width}x{self.height}, X,Y: {borderX}x{borderY}")
        fps = videoInfo.get_fps()
        totalOutputFrames = videoInfo.get_total_frames() * self.ceilInterpolateFactor

        log("Using backend: " + self.backend)
        self.setupModels(extraRestorationModels or [])
        self.outputScale = override_upscale_scale or self.modelScale

        log(f"Upscale Times: {self.outputScale}")
        log(f"Interpolate Factor: {self.interpolateFactor}")
        log(f"Total Output Frames: {totalOutputFrames}")
        log(f"Model Scale: {self.modelScale}")
        log(f"HDR Mode: {hdr_mode}")

        self.readBuffer = FFmpegRead(
            inputFile=inputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            fps=fps,
            borderX=borderX,
            borderY=borderY,
            hdr_mode=hdr_mode,
            backend=self.backend,
            device=self.device,
            gpu_id=self.gpu_id,
            dtype=self.precision,
            input_pixel_format=videoInfo.get_pixel_format(),
            ffmpeg_path=ffmpeg_path,
        )
        self.writeBuffer = FFmpegWrite(
            inputFile=inputFile,
            outputFile=outputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            fps=fps,
            crf=crf,
            audio_bitrate=audio_bitrate,
            pixelFormat=pixelFormat,
            overwrite=overwrite,
            encoder_args=encoder_args,
            output_args=output_args,
            benchmark=benchmark,
            slowmo_mode=slomo_mode,
            upscaleTimes=self.outputScale,
            interpolateFactor=self.interpolateFactor,
            video_encoder=video_encoder_preset,
            audio_encoder=audio_encoder_preset,
            subtitle_encoder=subtitle_encoder_preset,
            mpv_output=output_to_mpv,
            hdr_mode=hdr_mode,
            merge_subtitles=merge_subtitles,
            color_space=videoInfo.get_color_space(),
            color_primaries=videoInfo.get_color_primaries(),
            color_transfer=videoInfo.get_color_transfer(),
            ffmpeg_path=ffmpeg_path,
            ffmpeg_log_file=os.path.join(cwd or os.getcwd(), "ffmpeg_log.txt"),
        )
        self.mpv = MPVOutput(self.writeBuffer) if output_to_mpv else None
        self.informationHandler = InformationWriteOut(totalOutputFrames)

        if self.runWorkers():
            if not benchmark and not output_to_mpv:
                log(f"Partial output saved: {outputFile}")
            raise RenderCancelled

    def runWorkers(self) -> bool:
        """Run all workers to completion; return whether Ctrl+C cut the input short."""
        errors = Queue()

        def guarded(target):
            try:
                target()
            except BaseException as exc:
                errors.put(exc)

        targets = [self.render, self.readBuffer.read_frames_into_queue,
                   self.writeBuffer.write_out_frames, self.informationHandler.writeOutInformation]
        if self.mpv:
            targets.append(self.mpv.write_out_frames)
        threads = [Thread(target=guarded, args=(target,), daemon=True) for target in targets]
        cancelled = False

        def cancel(signum, frame):
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                log("Cancelling: finishing the current frame and finalizing output...")
                self.readBuffer.stop()

        previous_handler = signal.signal(signal.SIGINT, cancel)
        try:
            for thread in threads:
                thread.start()
            while any(thread.is_alive() for thread in threads):
                try:
                    raise errors.get(timeout=0.1)
                except Empty:
                    pass
            if not errors.empty():
                raise errors.get()
            return cancelled
        finally:
            signal.signal(signal.SIGINT, previous_handler)
            self.informationHandler.stopWriting()
            for process in [self.readBuffer.readProcess, self.writeBuffer.writeProcess,
                            self.mpv.proc if self.mpv else None]:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    def output_bytes(self, frame):
        """Upscale a frame and return its bytes at the output resolution."""
        if self.upscaleOption:
            frame = self.upscaleOption(frame)
        if self.outputScale != self.modelScale:
            return frame.get_resized_frame_bytes(self.width * self.outputScale, self.height * self.outputScale)
        return frame.get_frame_bytes()

    def render(self):
        frames_rendered = 0
        while (frame := self.readBuffer.get()) is not None:
            for extraRestoration in self.extraRestorationModels:
                frame = extraRestoration(frame)

            self.informationHandler.setFramesRendered(frames_rendered)
            if self.interpolateOption:
                transition = self.sceneDetect.detect(frame)
                for interpolated_frame in self.interpolateOption(img1=frame, transition=transition):
                    self.writeBuffer.writeQueue.put(self.output_bytes(interpolated_frame))

            self.writeBuffer.writeQueue.put(self.output_bytes(frame))
            frames_rendered += self.ceilInterpolateFactor
        self.informationHandler.stopWriting()
        self.writeBuffer.writeQueue.put(None)

    def setupModels(self, extraRestorationModels):
        """Load every model, unloading finished ones while the next TensorRT engine is built."""
        self.modelScale = 1
        self.extraRestorationModels = []
        if self.upscaleModel:
            log("Using Upscaling Model: " + self.upscaleModel)
            self.setupUpscale()
            self.upscaleOption.hotUnload()

        for model in extraRestorationModels:
            log("Using Extra Restoration Model: " + model)
            restoration = self.setupExtraRestoration(model)
            self.extraRestorationModels.append(restoration)
            restoration.hotUnload()

        if self.interpolateModel:
            log("Using Interpolation Model: " + self.interpolateModel)
            self.setupInterpolate()

        if self.upscaleOption:
            self.upscaleOption.hotReload()
        for restoration in self.extraRestorationModels:
            restoration.hotReload()

    def upscalePytorchObject(self, modelPath):
        from .pytorch.UpscaleTorch import UpscalePytorch

        return UpscalePytorch(
            modelPath,
            device=self.device,
            precision=self.precision,
            width=self.width,
            height=self.height,
            backend=self.backend,
            tilesize=self.tilesize,
            gpu_id=self.pytorch_gpu_id,
            trt_optimization_level=self.trt_optimization_level,
            hdr_mode=self.hdr_mode,
            trt_static_shape=not self.trt_dynamic_shapes,
        )

    def upscaleNCNNObject(self, modelPath, scale):
        from .ncnn.UpscaleNCNN import UpscaleNCNN

        return UpscaleNCNN(
            modelPath=os.path.join(modelPath, os.path.basename(modelPath)),
            num_threads=1,
            scale=scale,
            gpuid=self.ncnn_gpu_id,
            width=self.width,
            height=self.height,
            tilesize=self.tilesize,
        )

    def setupExtraRestoration(self, modelPath):
        if not self.uses_torch:  # DirectML restoration is rejected by the CLI
            return self.upscaleNCNNObject(modelPath, scale=1)
        restoration = self.upscalePytorchObject(modelPath)
        if restoration.getScale() != 1:
            raise ValueError("Restoration and denoising models must have scale 1")
        return restoration

    def setupUpscale(self):
        if self.uses_torch:
            self.upscaleOption = self.upscalePytorchObject(self.upscaleModel)
            self.modelScale = self.upscaleOption.getScale()
        elif self.backend == "ncnn":
            from .ncnn.UpscaleNCNN import getNCNNScale

            self.modelScale = getNCNNScale(modelPath=self.upscaleModel)
            self.upscaleOption = self.upscaleNCNNObject(self.upscaleModel, self.modelScale)
        else:
            from .onnx.UpscaleONNX import UpscaleONNX, getONNXScale

            self.modelScale = getONNXScale(self.upscaleModel)
            self.upscaleOption = UpscaleONNX(
                modelPath=self.upscaleModel,
                width=self.width,
                height=self.height,
                scale=self.modelScale,
            )

    def setupInterpolate(self):
        self.sceneDetect = SceneDetect(
            sceneChangeMethod=self.sceneDetectMethod,
            sceneChangeSensitivity=self.sceneDetectSensitivity,
            model_path=self.sceneDetectModelPath,
            model_backend=self.backend,
            model_dtype=self.precision,
            model_device=self.device,
        )
        log("Scene Detection " + ("Disabled" if self.sceneDetectMethod == "none" else "Enabled"))

        if self.uses_torch:
            from .pytorch.InterpolateTorch import interpolation_class

            self.interpolateOption = interpolation_class(self.interpolateModel)(
                modelPath=self.interpolateModel,
                ceilInterpolateFactor=self.ceilInterpolateFactor,
                width=self.width,
                height=self.height,
                device=self.device,
                dtype=self.precision,
                backend=self.backend,
                gpu_id=self.pytorch_gpu_id,
                UHDMode=self.UHD_mode,
                trt_optimization_level=self.trt_optimization_level,
                ensemble=self.ensemble,
                dynamicScaledOpticalFlow=self.dynamic_scaled_optical_flow,
                max_timestep=self.maxTimestep,
                hdr_mode=self.hdr_mode,
                trt_static_shape=not self.trt_dynamic_shapes,
            )
        else:
            from .ncnn.InterpolateNCNN import InterpolateRIFENCNN

            self.interpolateOption = InterpolateRIFENCNN(
                interpolateModelPath=self.interpolateModel,
                width=self.width,
                height=self.height,
                gpuid=self.ncnn_gpu_id,
                max_timestep=self.maxTimestep,
                interpolateFactor=self.ceilInterpolateFactor,
                hdr_mode=self.hdr_mode,
            )
