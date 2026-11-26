"""Named models from the upstream RVE model release, downloaded on first use."""
from pathlib import Path
import os
import shutil
import sys
import tempfile
import urllib.request

BASE_URL = "https://github.com/TNTwise/real-video-enhancer-models/releases/download/models/"
# name: (file, task, backends)
CATALOG = {
    "drunet": ("drunet_color.pth", "denoise", ("tensorrt", "pytorch")),
    "scunet": ("scunet_color_real_psnr.pth", "denoise", ("pytorch",)),
    "dncnn": ("dncnn_color_blind.pth", "denoise", ("pytorch",)),
    "animejanai-v3": ("2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth", "upscale", ("tensorrt", "pytorch")),
    "spanimation-v2": ("2x_ModernSpanimationV2.pth", "upscale", ("tensorrt", "pytorch")),
    "rife-4.26": ("rife4.26.pkl", "interpolate", ("tensorrt", "pytorch")),
    "deh264": ("deH264_SuperUltraCompact.safetensors", "restore", ("tensorrt", "pytorch")),
}


def validate_model(value, task, backend):
    if value in CATALOG:
        _, model_task, backends = CATALOG[value]
        if model_task != task or backend not in backends:
            raise ValueError(f"Model {value} does not support {task} with {backend}")
    elif not Path(value).exists():
        raise ValueError(f"Unknown model or missing path: {value}; see --list-models")


def resolve_model(value, task, backend, directory):
    validate_model(value, task, backend)
    if value not in CATALOG:
        return str(Path(value).resolve())
    directory = Path(directory).resolve()
    target = directory / CATALOG[value][0]
    if target.is_file() and target.stat().st_size:
        return str(target)
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {value}: {target.name}", file=sys.stderr)
    temporary = None
    try:
        with urllib.request.urlopen(BASE_URL + target.name, timeout=60) as response:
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
