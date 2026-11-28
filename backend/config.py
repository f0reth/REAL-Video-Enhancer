"""TOML defaults for the CLI. Explicit command-line options take precedence."""
import argparse
import json
import math
from pathlib import Path
import tomllib

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "rve.toml"
SECTIONS = {
    "output": {
        "output", "overwrite", "batch_extension", "crf", "video_encoder_preset",
        "audio_encoder_preset", "subtitle_encoder_preset", "audio_bitrate",
        "video_pixel_format", "merge_subtitles",
    },
    "render": {
        "input", "recursive", "start_time", "end_time", "upscale_model",
        "denoise_model", "extra_restoration_models", "interpolate_model",
        "interpolate_factor", "tilesize", "scene_detect_method", "scene_detect_model",
        "scene_detect_threshold", "border_detect", "hdr_mode", "uhd_mode",
        "slomo_mode", "dynamic_scaled_optical_flow", "ensemble", "override_upscale_scale",
    },
    "rve": {
        "backend", "device", "precision", "pytorch_gpu_id", "ncnn_gpu_id",
        "models_dir", "cwd", "tensorrt_opt_profile", "tensorrt_dynamic_shapes",
        "benchmark", "output_to_mpv",
    },
    "ffmpeg": {"ffmpeg_path", "encoder_args", "output_args"},
    "model_import": {"import_upscale_model", "model_name"},
}
PATH_KEYS = {"input", "output", "models_dir", "cwd", "scene_detect_model", "import_upscale_model"}
MODEL_KEYS = {"upscale_model", "denoise_model", "interpolate_model", "extra_restoration_models"}
LIST_KEYS = {"extra_restoration_models", "encoder_args", "output_args"}


def string_array(value):
    """Parse a JSON argument array supplied on the command line."""
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a JSON array of strings") from exc
    if not isinstance(result, list) or any(not isinstance(item, str) for item in result):
        raise argparse.ArgumentTypeError("Expected a JSON array of strings")
    return result


def load_config(path, parser):
    actions = {action.dest: action for action in parser._actions}
    with path.open("rb") as handle:
        document = tomllib.load(handle)
    result = {}
    for section, values in document.items():
        if section not in SECTIONS or not isinstance(values, dict):
            raise ValueError(f"Unknown or invalid section [{section}]")
        for key, value in values.items():
            label = f"[{section}].{key}"
            if key not in SECTIONS[section]:
                raise ValueError(f"Unknown setting {label}")
            action = actions[key]
            if key in LIST_KEYS:
                valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
                expected = "an array of strings"
            elif isinstance(action, argparse.BooleanOptionalAction):
                valid, expected = type(value) is bool, "a boolean"
            elif action.type is int:
                valid, expected = type(value) is int, "an integer"
            elif action.type is float:
                valid = type(value) in (int, float) and math.isfinite(value)
                expected = "a finite number"
            else:
                valid, expected = isinstance(value, str), "a string"
            if not valid:
                raise ValueError(f"{label} must be {expected}")
            if action.choices is not None and value not in action.choices:
                raise ValueError(f"{label} must be one of: {', '.join(map(str, action.choices))}")
            result[key] = value
    from .models import CATALOG
    for key, value in result.items():
        if key in PATH_KEYS and value:
            result[key] = str((path.parent / value).resolve())
        elif key == "ffmpeg_path" and ("/" in value or "\\" in value):
            result[key] = str((path.parent / value).resolve())
        elif key in MODEL_KEYS:
            def resolve(model):
                return model if not model or model in CATALOG or model.startswith("custom:") else str((path.parent / model).resolve())
            result[key] = [resolve(model) for model in value] if isinstance(value, list) else resolve(value)
    return result


def parse_with_config(parser, argv):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    group = selector.add_mutually_exclusive_group()
    group.add_argument("--config")
    group.add_argument("--no-config", action="store_true")
    selected, _ = selector.parse_known_args(argv)
    # Help remains available even when the settings file is malformed.
    if "--help" in argv or "-h" in argv:
        return parser.parse_args(argv)
    path = Path(selected.config).resolve() if selected.config else DEFAULT_CONFIG
    loaded = None
    if not selected.no_config and (selected.config is not None or path.exists()):
        try:
            defaults = load_config(path, parser)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot load config {path}: {exc}")
        # Remove file defaults for explicitly supplied options, including append arrays.
        explicit = {token.split("=", 1)[0] for token in argv}
        for action in parser._actions:
            if explicit.intersection(action.option_strings):
                defaults.pop(action.dest, None)
        parser.set_defaults(**defaults)
        loaded = str(path)
    args = parser.parse_args(argv)
    args.config = loaded
    return args
