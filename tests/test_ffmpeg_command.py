import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.src.FFmpegBuffers import FFmpegWrite
from backend.src.utils.VideoInfo import FFMpegInfo

HDR10 = {"color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "smpte2084"}


def write_command(**options):
    options = {
        "inputFile": "in.mp4", "outputFile": "out.mkv", "width": 64, "height": 36, "start_time": 0, "end_time": 1,
        "fps": 24, "crf": 18, "audio_bitrate": "192k", "pixelFormat": "yuv420p", "overwrite": False,
        "encoder_args": [], "output_args": [], "benchmark": False, "slowmo_mode": False, "upscaleTimes": 1,
        "interpolateFactor": 1, "video_encoder": "libx265", "audio_encoder": "copy_audio",
        "subtitle_encoder": "copy_subtitle", "hdr_mode": True, "mpv_output": False, "merge_subtitles": True,
        "ffmpeg_log_file": os.devnull, **options}
    with patch("backend.src.FFmpegBuffers.subprocess_popen_without_terminal"):
        return FFmpegWrite(**options).command()


def color_properties(stream_line):
    with patch("backend.src.utils.VideoInfo.subprocess_popen_without_terminal") as popen:
        popen.return_value.communicate.return_value = (None, stream_line)
        info = FFMpegInfo("in.mp4")
    return info.get_color_space(), info.get_color_primaries(), info.get_color_transfer()


class HDRPixelFormatTests(unittest.TestCase):
    def pixel_format(self, pixel_format, hdr):
        command = write_command(pixelFormat=pixel_format, hdr_mode=hdr)
        # The first -pix_fmt describes the raw input, the last one the encoder.
        return command[len(command) - command[::-1].index("-pix_fmt")]

    def test_hdr_output_is_10_bit(self):
        for name in ("yuv420p", "yuv422p", "yuv444p"):
            self.assertEqual(self.pixel_format(name, hdr=True), name + "10le")
            self.assertEqual(self.pixel_format(name + "10le", hdr=True), name + "10le")
            self.assertEqual(self.pixel_format(name, hdr=False), name)


class HDRColorTests(unittest.TestCase):
    def test_color_properties_are_read_from_the_stream_description(self):
        line = "Stream #0:0[0x1](und): Video: hevc (Main 10) (hev1 / 0x31766568), yuv420p10le({}), 64x64"
        for description, expected in (
            ("tv, bt2020nc/bt2020/smpte2084, progressive", ("bt2020nc", "bt2020", "smpte2084")),
            ("bt2020nc/bt2020/arib-std-b67", ("bt2020nc", "bt2020", "arib-std-b67")),
            ("tv, bt709, progressive", ("bt709", "bt709", "bt709")),
            ("tv, bt2020nc/unknown/unknown", ("bt2020nc", None, None)),
            ("tv, progressive", (None, None, None)),
        ):
            with self.subTest(description=description):
                self.assertEqual(color_properties(line.format(description)), expected)

    def test_only_preset_hdr_output_is_tagged(self):
        self.assertIn("-color_trc", write_command(**HDR10))
        for options in ({"hdr_mode": False}, {"encoder_args": ["-c:v", "libx265"]}):
            command = write_command(**HDR10, **options)
            for flag in ("-colorspace", "-color_primaries", "-color_trc"):
                self.assertNotIn(flag, command)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
    def test_encoded_video_keeps_the_source_colors(self):
        pixels = np.full((64, 64, 3), (50000, 10000, 5000), dtype=np.uint16)
        for transfer in ("smpte2084", "arib-std-b67"):
            for encoder in ("libx264", "libx265", "prores"):
                with self.subTest(transfer=transfer, encoder=encoder), tempfile.TemporaryDirectory() as directory:
                    output = str(Path(directory) / "out.mkv")
                    command = write_command(**{**HDR10, "color_transfer": transfer}, video_encoder=encoder, width=64,
                                            height=64, crf=1, outputFile=output, slowmo_mode=True)
                    subprocess.run(command, input=pixels.tobytes(), check=True, capture_output=True)
                    info = FFMpegInfo(output)
                    self.assertEqual(
                        (info.get_color_space(), info.get_color_primaries(), info.get_color_transfer()),
                        ("bt2020nc", "bt2020", transfer))
                    decoded = subprocess.run(
                        ["ffmpeg", "-v", "error", "-i", output, "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
                        check=True, capture_output=True).stdout
                    decoded = np.frombuffer(decoded, dtype=np.uint16).reshape(64, 64, 3)
                    np.testing.assert_allclose(decoded[32, 32], pixels[32, 32], atol=400)


if __name__ == "__main__":
    unittest.main()
