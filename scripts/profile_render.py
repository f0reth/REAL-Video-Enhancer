"""Profile a single render's worker and stage wall times without changing inference."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('render_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    render_args = args.render_args
    if render_args[:1] == ['--']:
        render_args = render_args[1:]
    if not render_args:
        parser.error('Pass explicit single-video render arguments after --')
    args.result.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backend.src.RenderVideo import Render
    from backend.src.FFmpegBuffers import FFmpegWrite
    from backend.src.utils.Frame import Frame
    from backend.cli import main as cli_main

    original = Render.render
    stages = defaultdict(lambda: {'calls': 0, 'seconds': 0.0})
    report = {'render_args': render_args}

    def timed(name, function):
        def call(*pos, **kw):
            start = time.perf_counter()
            try:
                return function(*pos, **kw)
            finally:
                stages[name]['calls'] += 1
                stages[name]['seconds'] += time.perf_counter() - start
        return call

    def profiled(render):
        render.extraRestorationModels = [timed(f'restoration:{i}', model)
                                        for i, model in enumerate(render.extraRestorationModels)]
        if render.upscaleOption:
            render.upscaleOption = timed('upscale', render.upscaleOption)
        if render.interpolateOption:
            interpolate = render.interpolateOption

            def timed_interpolate(*pos, **kw):
                # A generator must be timed during next(), excluding the work
                # done by the caller while the generator is suspended.
                frames = interpolate(*pos, **kw)
                if frames is None:
                    return
                iterator = iter(frames)
                advance = timed('interpolate', lambda: next(iterator))
                while True:
                    try:
                        frame = advance()
                    except StopIteration:
                        return
                    yield frame

            render.interpolateOption = timed_interpolate
            render.sceneDetect.detect = timed('scene', render.sceneDetect.detect)
        render.readBuffer.get = timed('read_queue', render.readBuffer.get)
        render.writeBuffer.writeQueue.put = timed('write_queue', render.writeBuffer.writeQueue.put)
        start = time.perf_counter()
        try:
            with ExitStack() as patches:
                patches.enter_context(patch.object(Frame, 'get_frame_bytes',
                    timed('output_conversion', Frame.get_frame_bytes)))
                patches.enter_context(patch.object(Frame, 'get_resized_frame_bytes',
                    timed('output_resize', Frame.get_resized_frame_bytes)))
                original(render)
        finally:
            report['render_worker_seconds'] = time.perf_counter() - start

    original_write = FFmpegWrite.write_out_frames

    def profile_write(writer):
        try:
            return timed('writer_total', original_write)(writer)
        finally:
            report['ffmpeg_returncode'] = writer.writeProcess.poll()

    with patch.object(Render, 'render', profiled), patch.object(FFmpegWrite, 'write_out_frames', profile_write):
        exit_code = cli_main(render_args)
    if 'render_worker_seconds' not in report:
        report['render_worker_complete'] = False
        if not exit_code:
            raise SystemExit('No render was profiled. Use a single input video, not a batch directory.')
    report.update(exit_code=exit_code, stages=dict(stages),
                  note='Wall times include GPU waits. writer_total overlaps the render worker '
                       'and includes encoder drain. Some backends convert frames inside model calls, '
                       'so their stage times may overlap. output_resize includes its own conversion '
                       'and, for CPU resizes, the nested output_conversion call.')
    args.result.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
