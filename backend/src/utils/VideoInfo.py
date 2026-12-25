import re
import subprocess

import cv2

from .Util import log, subprocess_popen_without_terminal


class FFMpegInfo:
    """Stream properties parsed from FFmpeg's description of the input."""

    def __init__(self, input_file: str, ffmpeg_path: str = "ffmpeg"):
        command = [ffmpeg_path, "-i", input_file, "-t", "00:00:00", "-f", "null", "/dev/null", "-hide_banner"]
        _, output = subprocess_popen_without_terminal(command, stderr=subprocess.PIPE, errors="replace").communicate()
        self.ffmpeg_output = output.lower().strip()
        # The first video line describes the input.
        lines = [line for line in output.split("\n") if "Stream #" in line and "Video" in line]
        self.stream_line = lines[0] if lines else None
        if self.stream_line is None:
            log("No video stream found in the input file.")

    def _color_properties(self) -> list[str | None]:
        """Return the matrix, primaries and transfer names, None where unspecified."""
        # e.g. "yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive)"
        description = re.search(r", \w+\(([^)]*)", self.stream_line or "")
        for entry in description[1].split(", ") if description else []:
            names = entry.split("/")
            # FFmpeg prints a single name when all three are the same.
            if entry in ("bt709", "smpte170m", "smpte240m"):
                names *= 3
            if len(names) == 3:
                return [None if name in ("unknown", "reserved", "gbr") else name for name in names]
        return [None, None, None]

    def get_color_space(self) -> str | None:
        return self._color_properties()[0]

    def get_color_primaries(self) -> str | None:
        return self._color_properties()[1]

    def get_color_transfer(self) -> str | None:
        return self._color_properties()[2]

    def get_pixel_format(self) -> str:
        if self.stream_line:
            try:
                return self.stream_line.split(",")[1].split("(")[0].strip()
            except IndexError:
                log("ERROR: Cant detect pixel format.")
        return None

    def is_hdr(self) -> bool:
        hdr_indicators = ["bt2020", "pq", "hdr10", "dolby vision", "hlg"]
        return any(indicator in self.ffmpeg_output for indicator in hdr_indicators)

    def get_bitrate(self) -> int:
        bitrate = re.search(r"bitrate: (\d+)", self.ffmpeg_output)
        return int(bitrate[1]) if bitrate else 0

    def get_codec(self) -> str:
        codec = re.search(r"video: (\w+)", self.ffmpeg_output)
        return codec[1] if codec else "unknown"

    def get_bit_depth(self) -> int:
        return 10 if "p10le" in self.ffmpeg_output else 8


class OpenCVInfo(FFMpegInfo):
    """Size, rate and length from OpenCV; everything else from FFmpeg."""

    def __init__(self, input_file: str, start_time: float | None = None, end_time: float | None = None, ffmpeg_path: str = "ffmpeg"):
        log("Getting Input Video Properties")
        self.start_time = start_time
        self.end_time = end_time
        self.cap = cv2.VideoCapture(input_file)
        super().__init__(input_file, ffmpeg_path)

    def is_valid_video(self) -> bool:
        return self.cap.isOpened() and self.cap.get(cv2.CAP_PROP_FRAME_COUNT) != 0

    def get_duration_seconds(self) -> float:
        end = self.end_time
        if end is None:
            end = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.get_fps()
        return end - (self.start_time or 0)

    def get_total_frames(self) -> int:
        if self.start_time or self.end_time:
            return int(self.get_duration_seconds() * self.get_fps())
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_width_x_height(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def get_fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS)

    def __del__(self):
        self.cap.release()


def print_video_info(video_info: OpenCVInfo):
    width, height = video_info.get_width_x_height()
    print(f"Duration: {video_info.get_duration_seconds()} seconds")
    print(f"Total Frames: {video_info.get_total_frames()}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {video_info.get_fps()}")
    print(f"Color Space: {video_info.get_color_space()}")
    print(f"Color Transfer: {video_info.get_color_transfer()}")
    print(f"Color Primaries: {video_info.get_color_primaries()}")
    print(f"Pixel Format: {video_info.get_pixel_format()}")
    print(f"Video Codec: {video_info.get_codec()}")
    print(f"Video Bitrate: {video_info.get_bitrate()} kbps")
    print(f"Is HDR: {video_info.is_hdr()}")
    print(f"Bit Depth: {video_info.get_bit_depth()}")
