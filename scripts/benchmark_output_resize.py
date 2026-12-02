"""Benchmark integer output downscaling: CPU cv2.INTER_AREA vs the GPU path.

"before" downloads the full model output and resizes it with OpenCV.
"after" is TorchUtils.tensor_to_frame(downscale=...), used by the renderer.
Outputs must match bit for bit.
"""
import argparse
import json
from pathlib import Path

import cv2
import torch

from benchmark_frames import compare
from backend.src.pytorch.TorchUtils import TorchUtils

CASES = (  # (model output width, height, downscale)
    (3840, 2160, 2),
    (7920, 4320, 2),
    (7680, 4320, 4),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    if not torch.cuda.is_available():
        parser.error('This benchmark requires CUDA')

    # Only tensor_to_frame is used, without device discovery or new streams.
    utils = TorchUtils.__new__(TorchUtils)
    utils.use_numpy = True
    torch.manual_seed(42)
    report = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'scope': 'FP16 model output', 'measurements': {}}
    with torch.inference_mode():
        for hdr in (False, True):
            utils.hdr_mode = hdr
            for width, height, factor in CASES:
                tensor = torch.rand((1, 3, height, width), device='cuda', dtype=torch.float16) * 1.2 - 0.1

                def before():
                    return cv2.resize(utils.tensor_to_frame(tensor), (width // factor, height // factor),
                                      interpolation=cv2.INTER_AREA)

                def after():
                    return utils.tensor_to_frame(tensor, downscale=factor)

                result = compare(before, after, torch.cuda.synchronize, args.runs)
                result['extra_peak_allocated_mib'] = {}
                for name, operation in (('before', before), ('after', after)):
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    operation()
                    torch.cuda.synchronize()
                    result['extra_peak_allocated_mib'][name] = (
                        torch.cuda.max_memory_allocated() - allocated) / 2**20
                key = f"{'hdr' if hdr else 'sdr'}_{width}x{height}_div{factor}"
                report['measurements'][key] = result
                print(key, {k: v for k, v in result.items() if k != 'samples_ms'}, flush=True)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
