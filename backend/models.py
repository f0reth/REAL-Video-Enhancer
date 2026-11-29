"""Built-in downloads and locally imported upscale models."""
from pathlib import Path
import os
import shutil
import sys
import tempfile
import urllib.request
import re

RVE_MODELS_URL = "https://github.com/TNTwise/real-video-enhancer-models/releases/download/models/"
# name: (download URL, task, backends); the URL's last segment is the local filename
CATALOG = {
    "drunet": (RVE_MODELS_URL + "drunet_color.pth", "denoise", ("tensorrt", "pytorch")),
    "scunet": (RVE_MODELS_URL + "scunet_color_real_psnr.pth", "denoise", ("pytorch",)),
    "dncnn": (RVE_MODELS_URL + "dncnn_color_blind.pth", "denoise", ("pytorch",)),
    "animejanai-v3": (RVE_MODELS_URL + "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth", "upscale", ("tensorrt", "pytorch")),
    "realesr-animevideov3": ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", "upscale", ("tensorrt", "pytorch")),
    "spanimation-v2": (RVE_MODELS_URL + "2x_ModernSpanimationV2.pth", "upscale", ("tensorrt", "pytorch")),
    "rife-4.26": (RVE_MODELS_URL + "rife4.26.pkl", "interpolate", ("tensorrt", "pytorch")),
    "deh264": (RVE_MODELS_URL + "deH264_SuperUltraCompact.safetensors", "restore", ("tensorrt", "pytorch")),
}


IMPORT_SUFFIXES = {".pth", ".pt", ".pkl", ".safetensors"}
IMPORT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def imported_model_path(value, directory):
    name = value.removeprefix("custom:")
    if not IMPORT_NAME.fullmatch(name) or name.endswith("."):
        raise ValueError("Imported model names must contain only letters, digits, '.', '_' and '-'")
    folder = Path(directory).resolve() / "imported" / name
    files = [p for p in folder.glob("model.*") if p.suffix in IMPORT_SUFFIXES and p.is_file() and p.stat().st_size]
    if len(files) != 1:
        raise ValueError(f"Imported model not found or invalid: {value} in {directory}")
    return files[0]


def import_upscale_model(source, directory, name=None):
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in IMPORT_SUFFIXES or not source.stat().st_size:
        raise ValueError("Import requires a nonempty .pth, .pt, .pkl or .safetensors model file")
    name = source.stem if name is None else name
    if not IMPORT_NAME.fullmatch(name) or name.endswith("."):
        raise ValueError("Specify --model-name using letters, digits, '.', '_' and '-'")
    # Avoid Windows reserved device names, including names with extensions.
    if name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError("Model name is reserved by Windows; choose another --model-name")
    root = Path(directory).resolve() / "imported"
    destination = root / name
    root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f"Imported model already exists: custom:{name}; choose another --model-name")
    with tempfile.TemporaryDirectory(prefix=".import-", dir=root) as temporary:
        staging = Path(temporary)
        shutil.copyfile(source, staging / ("model" + source.suffix.lower()))
        staging.rename(destination)
    return f"custom:{name}"


def list_imported_models(directory):
    root = Path(directory).resolve() / "imported"
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and not folder.name.startswith("."):
                name = f"custom:{folder.name}"
                yield name, imported_model_path(name, directory)


def validate_model(value, task, backend, directory):
    if value.startswith("custom:"):
        if task != "upscale" or backend not in ("pytorch", "tensorrt"):
            raise ValueError(f"Imported models are for PyTorch/TensorRT upscaling: {value}")
        imported_model_path(value, directory)
        return
    if value in CATALOG:
        _, model_task, backends = CATALOG[value]
        if model_task != task or backend not in backends:
            raise ValueError(f"Model {value} does not support {task} with {backend}")
    elif not Path(value).exists():
        raise ValueError(f"Unknown model or missing path: {value}; see --list-models")


def resolve_model(value, task, backend, directory):
    validate_model(value, task, backend, directory)
    if value.startswith("custom:"):
        return str(imported_model_path(value, directory))
    if value not in CATALOG:
        return str(Path(value).resolve())
    directory = Path(directory).resolve()
    url = CATALOG[value][0]
    target = directory / url.rsplit("/", 1)[-1]
    if target.is_file() and target.stat().st_size:
        return str(target)
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {value}: {target.name}", file=sys.stderr)
    temporary = None
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                shutil.copyfileobj(response, output)
            length = response.headers.get("Content-Length")
            size = temporary.stat().st_size
            if not size or (length is not None and size != int(length)):
                raise OSError("Incomplete model download")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(target)
