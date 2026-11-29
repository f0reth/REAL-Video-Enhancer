import os
import argparse
import sys
from pathlib import Path
from backend.src.version import __version__
from backend.src.utils.Util import log


class HandleApplication:
    def __init__(self, argv=None):
        self.exit_code = 0
        self.args = self.handleArguments(argv)
        if self.args.denoise_only:
            self.args.upscale_model = None
            self.args.interpolate_model = None
            self.args.interpolate_factor = 1.0
            self.args.override_upscale_scale = None
            self.args.extra_restoration_models = []
            self.args.slomo_mode = False
        if self.args.model_name and not self.args.import_upscale_model:
            self.parser.error("--model-name requires --import-upscale-model")
        if self.args.show_config:
            import json
            print(json.dumps(vars(self.args), indent=2, ensure_ascii=False))
            return
        if self.args.import_upscale_model:
            from .models import import_upscale_model
            name = import_upscale_model(self.args.import_upscale_model, self.args.models_dir, self.args.model_name)
            print(f"Imported: {name}")
            print(f"Use --upscale-model {name}, or set [render] upscale_model = \"{name}\" in rve.toml")
            return
        if self.args.list_models:
            from .models import CATALOG, list_imported_models
            for name, (_, task, backends) in CATALOG.items():
                print(f"{name:22} {task:12} {', '.join(backends)}")
            for name, path in list_imported_models(self.args.models_dir):
                print(f"{name:22} {'upscale':12} pytorch, tensorrt  {path}")
            return
        if self.args.version:
            print(__version__)
            return
        if self.args.list_backends:
            self.listBackends()
            return
        if not self.args.print_video_info:
            self.checkArguments()
        elif not os.path.isfile(self.args.print_video_info):
            self.parser.error("Video does not exist: " + self.args.print_video_info)
        import shutil
        self.ffmpeg_path = shutil.which(self.args.ffmpeg_path)
        if not self.ffmpeg_path:
            self.parser.error("FFmpeg not found. Install FFmpeg on PATH or set --ffmpeg-path.")
        if self.args.print_video_info:
            from backend.src.utils.VideoInfo import OpenCVInfo, print_video_info
            print_video_info(OpenCVInfo(self.args.print_video_info, ffmpeg_path=self.ffmpeg_path))
            return
        from .models import resolve_model
        a = self.args
        from pathlib import Path
        if a.cwd:
            a.cwd = str(Path(a.cwd).resolve())
        if a.scene_detect_model:
            a.scene_detect_model = str(Path(a.scene_detect_model).resolve())
        for attr, task in [("upscale_model", "upscale"), ("interpolate_model", "interpolate"), ("denoise_model", "denoise")]:
            value = getattr(a, attr)
            if value:
                setattr(a, attr, resolve_model(value, task, a.backend, a.models_dir))
        a.extra_restoration_models = [resolve_model(v, "restore", a.backend, a.models_dir)
                                      for v in (a.extra_restoration_models or [])]
        if a.denoise_model:
            a.extra_restoration_models.insert(0, a.denoise_model)
        if self.jobs is not None:
            from .batch import run_jobs
            self.exit_code = run_jobs(a, self.ffmpeg_path, self.jobs)
        else:
            self.renderVideo()

    def listBackends(self):
        from backend.src.utils.BackendDetect import (
            BackendDetect
        )
        half_prec_supp = False
        availableBackends = []
        printMSG = "RVE Backend Version: " + __version__ + "\n"
        backendDetect = BackendDetect()

        tensorrt_ver = backendDetect.get_tensorrt()
        pytorch_device, pytorch_version = backendDetect.pytorch_device, backendDetect.pytorch_version
        ncnn_ver = backendDetect.get_ncnn()

        if tensorrt_ver:
            """
            checks for tensorrt availability, and the current gpu works with it (if half precision is supported)
            Trt 10 only supports RTX 20 series and up.
            Half precision is only availaible on RTX 20 series and up
            """

            half_prec_supp = backendDetect.get_half_precision()
            if half_prec_supp:
                availableBackends.append("tensorrt")
                printMSG += f"TensorRT Version: {tensorrt_ver}\n"
            else:
                printMSG += "ERROR: Cannot use tensorrt backend, as it is not supported on your current GPU"

        if pytorch_device:

            availableBackends.append(f"pytorch ({pytorch_device})")
            printMSG += f"PyTorch Version: {pytorch_version}\n"
            half_prec_supp = backendDetect.get_half_precision()
            pyTorchGpus = backendDetect.get_gpus_torch()
            for i, gpu in enumerate(pyTorchGpus):
                printMSG += f"PyTorch GPU {i}: {gpu}\n"

        if ncnn_ver:
            availableBackends.append("ncnn")
            ncnnGpus = backendDetect.get_gpus_ncnn()
            printMSG += f"NCNN Version: 20220729\n"
            from rife_ncnn_vulkan_python import Rife

            for i, gpu in enumerate(ncnnGpus):
                printMSG += f"NCNN GPU {i}: {gpu}\n"

        printMSG += f"Half precision support: {half_prec_supp}\n"
        printMSG += ("Available Backends: " + str(availableBackends))
        self.printMSG = printMSG
        print(printMSG)

    def renderVideo(self):

        from backend.src.RenderVideo import Render


        Render(
            # model settings
            inputFile=self.args.input,
            outputFile=self.args.output or os.devnull,
            interpolateModel=self.args.interpolate_model,
            interpolateFactor=self.args.interpolate_factor,
            upscaleModel=self.args.upscale_model,
            extraRestorationModels=self.args.extra_restoration_models,
            sceneDetectModel=self.args.scene_detect_model,
            tile_size=self.args.tilesize,
            # backend settings
            device=self.args.device,
            backend=self.args.backend,
            precision=self.args.precision if self.args.device != "cpu" else "float32",
            pytorch_gpu_id=self.args.pytorch_gpu_id,
            ncnn_gpu_id=self.args.ncnn_gpu_id,
            cwd=self.args.cwd,
            # ffmpeg settings
            ffmpeg_path = self.ffmpeg_path,
            start_time=self.args.start_time,
            end_time=self.args.end_time,
            overwrite=self.args.overwrite,
            crf=self.args.crf,
            video_encoder_preset=self.args.video_encoder_preset,
            audio_encoder_preset=self.args.audio_encoder_preset,
            subtitle_encoder_preset=self.args.subtitle_encoder_preset,
            audio_bitrate=self.args.audio_bitrate,
            benchmark=self.args.benchmark,
            encoder_args=self.args.encoder_args,
            output_args=self.args.output_args,
            border_detect=self.args.border_detect,
            hdr_mode=self.args.hdr_mode,
            pixelFormat=self.args.video_pixel_format,
            merge_subtitles=self.args.merge_subtitles,
            # misc settings
            sceneDetectMethod=self.args.scene_detect_method,
            sceneDetectSensitivity=self.args.scene_detect_threshold,
            trt_optimization_level=self.args.tensorrt_opt_profile,
            trt_dynamic_shapes=self.args.tensorrt_dynamic_shapes,
            override_upscale_scale=self.args.override_upscale_scale,
            UHD_mode=self.args.uhd_mode,
            drba=False,
            slomo_mode=self.args.slomo_mode,
            dynamic_scaled_optical_flow=self.args.dynamic_scaled_optical_flow,
            ensemble=self.args.ensemble,
            output_to_mpv=self.args.output_to_mpv,
        )


    def handleArguments(self, argv=None):
        """_summary_

        Args:
            args (_type_): _description_

        """
        parser = argparse.ArgumentParser(
            description="Upscale and interpolate videos without a GUI",
            allow_abbrev=False
        )

        parser.add_argument(
            "-i",
            "--input",
            default=None,
            help="input video path",
            type=str,
        )
        parser.add_argument(
            "-o",
            "--output",
            default=None,
            help="output video path",
            type=str,
        )
        parser.add_argument(
            "--start-time",
            default=None,
            help="Start of video to be rendered in seconds",
            type=float,
        )
        parser.add_argument(
            "--end-time",
            default=None,
            help="End of video to be rendered in seconds",
            type=float,
        )

        parser.add_argument(
            "--ffmpeg-path",
            default="ffmpeg",
            help="Path to the ffmpeg executable",
            type=str,
        )


        parser.add_argument(
            "-b",
            "--backend",
            help="backend used to upscale image. (pytorch/ncnn/tensorrt/directml, default=tensorrt)",
            default="tensorrt",
            choices=["pytorch", "ncnn", "tensorrt", "directml"],
            type=str,
        )
        parser.add_argument(
            "--upscale-model",
            help="Upscale model name, custom:imported-name, or local model path.",
            type=str,
        )
        parser.add_argument(
            "--extra-restoration-models",
            help="Direct path to a compression fixer model, will automatically inference if model are valid. (1x only) Can be parsed multiple times.",
            action='append',
        )
        parser.add_argument(
            "--interpolate-model",
            help="Path to a local interpolation model.",
            type=str,
        )
        parser.add_argument(
            "--interpolate-factor",
            help="Multiplier for interpolation, will round up to nearest integer for interpolation but the fps will be correct",
            type=float,
            default=1.0,
        )
        parser.add_argument(
            "--precision",
            help="sets precision for model, (auto/float16/float32, default=auto)",
            default="auto",
            choices=["auto", "float16", "float32"],
        )
        parser.add_argument(
            "--tensorrt-opt-profile",
            help="sets tensorrt optimization profile for model, (1/2/3/4/5, default=3)",
            type=int,
            default=3,
        )
        parser.add_argument(
            "--tensorrt-dynamic-shapes",
            help="Saves time by generating a dynamic engine so the tensorrt engine can be used with multiple resolutions.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--scene-detect-method",
            help="Scene change detection to avoid interpolating transitions. (options=mean, mean_segmented, none)\nMean segmented splits up an image, and if an arbitrary number of segments changes are detected within the segments, it will trigger a scene change. (lower sensativity thresholds are not recommended)",
            type=str,
            default="pyscenedetect",
        )
        parser.add_argument(
            "--scene-detect-model",
            help="Path to scene change model to use with model-based scene detection.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--scene-detect-threshold",
            help="Scene change detection sensitivity, lower number means it has a higher chance of detecting scene changes, with risk of detecting too many.",
            type=float,
            default=4.0,
        )
        parser.add_argument(
            "--overwrite",
            help="Overwrite output video if it already exists.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--border-detect",
            help="Detects current borders and removes them, useful for removing black bars.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--crf",
            help="Constant rate factor for videos, lower setting means higher quality.",
            default=18,
            type=int,
        )
        parser.add_argument(
            "--video-encoder-preset",
            help="encoder preset that sets default encoder settings useful for hardware encoders. (Overridden by --encoder-args)",
            default="libx264",
            choices=[
                "libx264",
                "libx265",
                "vp9",
                "av1",
                "prores",
                "ffv1",
                "x264_vulkan",
                "x264_nvenc",
                "x265_nvenc",
                "av1_nvenc",
                "x264_vaapi",
                "x265_vaapi",
                "av1_vaapi",
            ],
            type=str,
        )
        parser.add_argument(
            "--video-pixel-format",
            help="pixel format for output video. (Overridden by --encoder-args)",
            default="yuv420p",
            choices=[
                "yuv420p",
                "yuv422p",
                "yuv444p",
                "yuv420p10le",
                "yuv422p10le",
                "yuv444p10le",
            ],
            type=str,
        )

        parser.add_argument(
            "--audio-encoder-preset",
            help="encoder preset that sets default encoder settings. (Overridden by --encoder-args)",
            default="copy_audio",
            choices=[
                "aac",
                "libmp3lame",
                "opus",
                "copy_audio",
            ],
            type=str,
        )
        parser.add_argument(
            "--subtitle-encoder-preset",
            help="encoder preset that sets default encoder settings",
            default="copy_subtitle",
            choices=[
                "srt",
                "ass",
                "webvtt",
                "copy_subtitle",
            ],
            type=str,
        )
        parser.add_argument(
            "--audio-bitrate",
            help="bitrate for audio if preset is used",
            default="192k",
            type=str,
        )

        from .config import string_array
        parser.add_argument("--encoder-args", type=string_array, default=[], help="JSON array replacing FFmpeg encoder/pixel format settings")
        parser.add_argument("--output-args", type=string_array, default=[], help="JSON array of additional FFmpeg output options")
        parser.add_argument(
            "--tilesize",
            help="upscale images in smaller chunks, default is the size of the input video",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--device",
            help="Device used for inference. CUDA is used for any CUDA/ROCm device, MPS is for MacOS, and CPU is for well, cpu (cuda, mps, xpu, cpu - float32 only)",
            default="auto",
            choices=[
                "auto",
                "cuda",
                "mps",
                "xpu",
                "cpu",
            ]
        )
        parser.add_argument(
            "--pytorch-gpu-id",
            help="GPU ID for pytorch backend, default is 0",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--ncnn-gpu-id",
            help="GPU ID for ncnn backend, default is 0",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--benchmark",
            help="Benchmark without saving video",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--uhd-mode",
            help="Lowers the resoltion flow is calculated at, speeding up model and saving vram. Helpful for higher resultions.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--slomo-mode",
            help="Instead of increasing framerate, it will remain the same while just increasing the length of the video.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--hdr-mode",
            help="Appends ffmpeg command to re encode with hdr colorspace",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--dynamic-scaled-optical-flow",
            help="Scale the optical flow based on the difference between frames, currently only works with the pytorch backend.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--print-video-info",
            help="Print video information of the given video to this argument and exits.",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--ensemble",
            help="Use ensemble when interpolating if the model supports it.",
            action=argparse.BooleanOptionalAction,
            default=False,
        )

        parser.add_argument(
            "--output-to-mpv",
            help="Outputs to mpv instead of an output file (requires mpv to be installed)",
            action=argparse.BooleanOptionalAction,
            default=False,
        )
        parser.add_argument(
            "--list-backends",
            help="list out available backends and exits",
            action="store_true",
        )
        parser.add_argument(
            "--version",
            help="prints backend version and exits",
            action="store_true",
        )

        parser.add_argument(
            "--merge-subtitles",
            help="Merges subtitles into output video",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        parser.add_argument(
            "--override-upscale-scale",
            help="Output scale multiplier, for example 2 for 2x output using a 4x model.",
            type=int,
            default=None,
        )
        parser.add_argument(
            "--cwd",
            help="current working directory for the app",
            type=str,
            default=None,
        )
        parser.add_argument("--denoise-model", metavar="NAME_OR_PATH", help="Denoising model, e.g. drunet (downloaded automatically)")
        parser.add_argument("--denoise-only", action="store_true", help="Disable interpolation, upscaling and extra restoration from the configuration")
        parser.add_argument("--models-dir", default=str(Path(__file__).resolve().parent.parent / "models"), help="Model download and TensorRT engine cache directory")
        parser.add_argument("--list-models", action="store_true", help="List downloadable and imported models with supported backends")
        parser.add_argument("--import-upscale-model", metavar="PATH", help="Copy a local PyTorch upscale model into models_dir and exit")
        parser.add_argument("--model-name", help="Name for the imported model (default: source file stem)")
        parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=False, help="Include subdirectories for directory input")
        parser.add_argument("--batch-extension", choices=["mkv", "mp4", "mov", "webm", "avi"], default="mkv", help="Output container extension for directory input")
        config = parser.add_mutually_exclusive_group()
        config.add_argument("--config", help="Read this TOML file instead of the application rve.toml")
        config.add_argument("--no-config", action="store_true", help="Use built-in defaults without reading a file")
        parser.add_argument("--show-config", action="store_true", help="Print effective settings as JSON and exit")
        self.parser = parser
        from .config import parse_with_config
        return parse_with_config(parser, list(sys.argv[1:] if argv is None else argv))

    def checkArguments(self):
        from pathlib import Path
        import math
        a = self.args
        def require(condition, message):
            if not condition:
                self.parser.error(message)
        require(not ((a.output_to_mpv or a.benchmark) and (a.encoder_args or a.output_args)),
                "Custom FFmpeg arguments require file output (not benchmark or mpv)")
        require(a.input is not None, "--input is required")
        require(Path(a.input).exists(), "Input video or directory does not exist")
        self.jobs = None
        from .batch import processing_names, output_name
        operations = processing_names(a)
        if Path(a.input).is_dir():
            require(a.output is not None, "Directory input requires an output directory")
            require(not a.benchmark and not a.output_to_mpv, "Directory input cannot be combined with benchmark or mpv")
            from .batch import plan_jobs
            try:
                self.jobs = plan_jobs(a.input, a.output, a.recursive, a.batch_extension, operations)
            except ValueError as exc:
                self.parser.error(str(exc))
        else:
            require(not a.recursive, "--recursive requires directory input")
        require(a.output is not None or a.benchmark or a.output_to_mpv,
                "--output is required unless --benchmark or --output-to-mpv is used")
        if a.output and self.jobs is None:
            require(Path(a.input).resolve() != Path(a.output).resolve(),
                    "Input and output must be different files")
            if not a.benchmark and not a.output_to_mpv:
                destination = Path(a.output)
                extension = destination.suffix.lstrip('.')
                require(bool(extension), "Single-video output requires a file extension")
                a.output = str(destination.with_name(output_name(a.input, extension, operations)))
            require(Path(a.input).resolve() != Path(a.output).resolve(),
                    "Input and output must be different files")
            require(not Path(a.output).exists() or a.overwrite or a.benchmark,
                    "Output already exists; use --overwrite to replace it")
            require(Path(a.output).parent.is_dir(), "Output directory does not exist")
        require(a.tilesize >= 0, "--tilesize must be nonnegative")
        require(math.isfinite(a.interpolate_factor) and a.interpolate_factor >= 1,
                "--interpolate-factor must be finite and at least 1")
        require((a.interpolate_factor > 1) == bool(a.interpolate_model),
                "Use --interpolate-model together with --interpolate-factor greater than 1")
        from .models import validate_model
        try:
            for value, task in [(a.upscale_model, "upscale"), (a.interpolate_model, "interpolate"), (a.denoise_model, "denoise")]:
                if value:
                    validate_model(value, task, a.backend, a.models_dir)
            for value in a.extra_restoration_models or []:
                validate_model(value, "restore", a.backend, a.models_dir)
        except ValueError as exc:
            self.parser.error(str(exc))
        require(a.scene_detect_model is None or Path(a.scene_detect_model).is_file(), "Scene detection model does not exist")
        require(a.scene_detect_method.lower() in ("mean", "mean_diff", "mean_segmented", "pyscenedetect", "none")
                or a.scene_detect_model is not None,
                "Unknown scene detection method without a model: use mean, mean_diff, mean_segmented, pyscenedetect or none; model-based detection requires --scene-detect-model")
        require(a.backend != "directml" or not (a.denoise_model or a.extra_restoration_models), "DirectML does not support restoration")
        for value in [a.start_time, a.end_time]:
            require(value is None or (math.isfinite(value) and value >= 0),
                    "Start/end times must be finite and nonnegative")
        require(a.end_time is None or a.end_time > (a.start_time or 0),
                "--end-time must be greater than --start-time")
        require(not (a.backend == "ncnn" and a.hdr_mode), "NCNN does not support HDR")
        require(not (a.backend == "directml" and a.interpolate_model),
                "DirectML does not support interpolation")
        require(1 <= a.tensorrt_opt_profile <= 5, "TensorRT optimization profile must be 1–5")
        require(a.override_upscale_scale is None or a.override_upscale_scale > 0,
                "--override-upscale-scale must be positive")
        require(a.pytorch_gpu_id >= 0 and a.ncnn_gpu_id >= 0, "GPU IDs must be nonnegative")
        require(a.cwd is None or Path(a.cwd).is_dir(), "--cwd must be an existing directory")


def main(argv=None):
    try:
        return HandleApplication(argv).exit_code
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
