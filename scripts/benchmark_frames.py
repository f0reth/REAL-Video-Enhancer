"""Compare frame hot paths to their pre-optimization implementations."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.src.pytorch.TorchUtils import TorchUtils
from backend.src.utils.Util import resize_image_bytes


def compare(before, after, sync, runs):
    np.testing.assert_array_equal(before(), after())
    for _ in range(3):
        before()
        after()
    samples = {'before': [], 'after': []}
    for run in range(runs):
        # Alternate order to reduce temperature/load drift bias.
        pair = [('before', before), ('after', after)]
        for name, fn in pair if run % 2 else reversed(pair):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            samples[name].append((time.perf_counter() - start) * 1000)
    medians = {name + '_ms': statistics.median(values) for name, values in samples.items()}
    return {**medians, 'speedup': medians['before_ms'] / medians['after_ms'],
            'samples_ms': samples, 'equal': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    sync = (lambda: torch.cuda.synchronize(args.device)) if args.device.startswith('cuda') else (lambda: None)
    rng = np.random.default_rng(42)
    report = {'torch': torch.__version__, 'device': args.device, 'measurements': {}}
    with torch.inference_mode():
        for width, height in ((1920, 1080), (3840, 2160)):
            tensor = torch.tensor(rng.random((1, 3, height, width), dtype=np.float32),
                                  device=args.device, dtype=torch.float16)
            def old_scene():
                arr = TorchUtils.tensor_to_np(tensor)
                return (np.clip(arr.astype(np.float32), 0, 1) * 255).round().astype(np.uint8)
            report['measurements'][f'scene_{width}x{height}'] = compare(
                old_scene, lambda: TorchUtils.tensor_to_sdr_np(tensor), sync, args.runs)
            image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            def old_resize():
                # Original hot path copied the whole buffer to count its bytes.
                channels = len(bytes(image)) / (height * width)
                assert channels == 3
                return resize_image_bytes(image, width, height, width // 2, height // 2)
            report['measurements'][f'resize_{width}x{height}'] = compare(
                old_resize, lambda: resize_image_bytes(image, width, height, width // 2, height // 2),
                lambda: None, args.runs)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
