"""Research benchmark: SDR 2x area downsampling before GPU-to-CPU transfer.

This prototype is not used by the application. It compares quantization then
OpenCV resizing on the CPU with quantization then 2x area averaging on the GPU.
"""
import argparse
import json
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from benchmark_frames import compare
from backend.src.pytorch.TorchUtils import TorchUtils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    if not torch.cuda.is_available():
        parser.error('This research benchmark requires CUDA')

    # Only tensor_to_frame is used, without device discovery or new streams.
    utils = TorchUtils.__new__(TorchUtils)
    utils.hdr_mode = False
    utils.use_numpy = True
    torch.manual_seed(42)
    report = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'scope': 'SDR, FP16 input, exactly 2x downsampling', 'measurements': {}}
    with torch.inference_mode():
        for width, height in ((3840, 2160), (7680, 4320)):
            tensor = torch.rand((1, 3, height, width), device='cuda', dtype=torch.float16)

            def before():
                return cv2.resize(utils.tensor_to_frame(tensor), (width // 2, height // 2),
                                  interpolation=cv2.INTER_AREA)

            def after():
                # Preserve the renderer's FP16 quantization before averaging.
                # OpenCV RGB8 INTER_AREA at exactly 2x rounds half up.
                quantized = tensor.clamp(0, 1).mul(255).round().float()
                resized = F.avg_pool2d(quantized, 2).add_(0.5).floor_().to(torch.uint8)
                return resized[0].permute(1, 2, 0).contiguous().cpu().numpy()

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
            report['measurements'][f'{width}x{height}'] = result
            print(width, {k: v for k, v in result.items() if k != 'samples_ms'}, flush=True)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
