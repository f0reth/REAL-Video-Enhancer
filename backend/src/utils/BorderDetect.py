import re
import subprocess

from .Util import subprocess_popen_without_terminal


class BorderDetect:
    def __init__(self, inputFile, ffmpeg_path="ffmpeg"):
        self.inputFile = inputFile
        self.ffmpeg_path = ffmpeg_path

    def getBorders(self) -> tuple[int, int, int, int]:
        """Return (width, height, x, y) of the least cropped area FFmpeg detects."""
        process = subprocess_popen_without_terminal(
            [self.ffmpeg_path, "-i", self.inputFile, "-vf", "cropdetect", "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        _, output = process.communicate()
        # Entirely black frames report negative sizes, which this pattern skips.
        crops = [tuple(map(int, crop)) for crop in re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", output)]
        crops = [crop for crop in crops if crop[0] and crop[1]]
        if not crops:
            raise RuntimeError("No valid borders detected")
        return max(crops, key=lambda crop: crop[0] * crop[1])
