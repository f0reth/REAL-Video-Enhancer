"""FFmpeg decode/encode processes and the frame queues that feed them."""
import queue
import subprocess
import time
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from .utils.Encoders import AUDIO_ENCODERS, SUBTITLE_ENCODERS, VIDEO_ENCODERS
from .utils.Frame import Frame
from .utils.Util import log, subprocess_popen_without_terminal

HDR_PIXEL_FORMATS = {
    "yuv420p": "yuv420p10le",
    "yuv422p": "yuv422p10le",
    "yuv444p": "yuv444p10le",
}


def raw_pixel_format(hdr_mode: bool) -> str:
    return "rgb48le" if hdr_mode else "rgb24"


class FFmpegRead:
    def __init__(
        self,
        inputFile,
        width,
        height,
        start_time,
        end_time,
        fps,
        borderX,
        borderY,
        hdr_mode,
        backend: str = "pytorch",
        device: str = "cuda",
        gpu_id: int = 0,
        dtype: str = "float16",
        input_pixel_format: str | None = None,
        ffmpeg_path: str = "ffmpeg",
    ):
        self.inputFile = inputFile
        self.width = width
        self.height = height
        self.start_time = start_time
        self.end_time = end_time
        self.fps = fps
        self.borderX = borderX
        self.borderY = borderY
        self.hdr_mode = hdr_mode
        self.backend = backend
        self.device = device
        self.gpu_id = gpu_id
        self.dtype = dtype
        self.ffmpeg_path = ffmpeg_path
        # SDR yuv420p is piped as is (half the size of RGB) and converted here.
        self.pipe_yuv420p = input_pixel_format == "yuv420p" and not hdr_mode
        if self.pipe_yuv420p:
            self.inputFrameChunkSize = width * height * 3 // 2
        else:
            self.inputFrameChunkSize = width * height * (6 if hdr_mode else 3)
        command = self.command()
        log("FFMPEG READ COMMAND: " + str(command))
        self.readProcess = subprocess_popen_without_terminal(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.readQueue = queue.Queue(maxsize=25)
        self.stopped = Event()

    def command(self) -> list[str]:
        return [
            self.ffmpeg_path,
            "-ss", str(self.start_time),
            "-i", self.inputFile,
            "-t", str(self.end_time - self.start_time),
            "-vf", f"crop={self.width}:{self.height}:{self.borderX}:{self.borderY},scale=w=iw*sar:h=ih",
            "-f", "image2pipe",
            "-pix_fmt", "yuv420p" if self.pipe_yuv420p else raw_pixel_format(self.hdr_mode),
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            # Match the writer's rate; otherwise FFmpeg duplicates frames up to the nominal rate.
            "-r", str(self.fps),
            "-",
        ]

    def read_frame(self) -> bytes | None:
        chunk = self.readProcess.stdout.read(self.inputFrameChunkSize)
        if len(chunk) < self.inputFrameChunkSize:
            return None
        if self.pipe_yuv420p:
            # The Y, U and V planes are concatenated into one (height * 3 / 2, width) image.
            yuv_image = np.frombuffer(chunk, dtype=np.uint8).reshape(self.height * 3 // 2, self.width)
            chunk = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2RGB_I420).tobytes()
        return chunk

    def _put(self, item):
        """Queue an item, giving up once the reader is stopped."""
        while not self.stopped.is_set():
            try:
                self.readQueue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def read_frames_into_queue(self):
        while not self.stopped.is_set():
            chunk = self.read_frame()
            if chunk is None:
                break
            frame = Frame(self.backend, self.width, self.height, self.device, self.gpu_id, self.hdr_mode, self.dtype)
            self._put(frame.set_frame_bytes(chunk))
        if self.stopped.is_set():
            return
        if self.readProcess.wait() != 0:
            raise RuntimeError("FFmpeg failed to decode input video")
        self._put(None)

    def get(self) -> Frame | None:
        while not self.stopped.is_set():
            try:
                return self.readQueue.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def stop(self):
        self.stopped.set()
        if self.readProcess.poll() is None:
            self.readProcess.terminate()


class FFmpegWrite:
    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        width: int,
        height: int,
        start_time: float,
        end_time: float,
        fps: float,
        crf: str,
        audio_bitrate: str,
        pixelFormat: str,
        overwrite: bool,
        encoder_args: list[str] | None,
        output_args: list[str] | None,
        benchmark: bool,
        slowmo_mode: bool,
        upscaleTimes: int,
        interpolateFactor: float,
        video_encoder: str,
        audio_encoder: str,
        subtitle_encoder: str,
        hdr_mode: bool,
        mpv_output: bool,
        merge_subtitles: bool,
        color_space: str | None = None,
        color_primaries: str | None = None,
        color_transfer: str | None = None,
        ffmpeg_path: str = "ffmpeg",
        ffmpeg_log_file: str = "ffmpeg_log.txt",
    ):
        self.inputFile = inputFile
        self.outputFile = outputFile
        self.start_time = start_time
        self.end_time = end_time
        self.outputWidth = width * upscaleTimes
        self.outputHeight = height * upscaleTimes
        self.outputFPS = fps if slowmo_mode else fps * interpolateFactor
        self.crf = crf
        self.audio_bitrate = audio_bitrate
        self.pixelFormat = HDR_PIXEL_FORMATS.get(pixelFormat, pixelFormat) if hdr_mode else pixelFormat
        self.overwrite = overwrite
        self.encoder_args = encoder_args or []
        self.output_args = output_args or []
        self.benchmark = benchmark
        self.slowmo_mode = slowmo_mode
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.subtitle_encoder = subtitle_encoder
        self.hdr_mode = hdr_mode
        self.mpv_output = mpv_output
        self.merge_subtitles = merge_subtitles
        self.color_space = color_space
        self.color_primaries = color_primaries
        self.color_transfer = color_transfer
        self.ffmpeg_path = ffmpeg_path
        self.ffmpeg_log_file = ffmpeg_log_file
        self.writeQueue = queue.Queue(maxsize=25)
        self.writeProcess = None
        self.ffmpeg_log = open(self.ffmpeg_log_file, "w", encoding="utf-8")
        command = self.command()
        log("\nFFMPEG WRITE COMMAND: " + str(command) + "\n")
        try:
            self.writeProcess = subprocess_popen_without_terminal(
                command,
                stdin=subprocess.PIPE,
                stderr=self.ffmpeg_log,
                stdout=subprocess.PIPE if self.mpv_output else self.ffmpeg_log,
                text=True,
            )
        except OSError as exc:
            log(str(exc))
            self.onErroredExit()

    def command(self) -> list[str]:
        if self.mpv_output:
            return self._mpv_command()
        if self.benchmark:
            return self._benchmark_command()
        return self._file_command()

    def _raw_input_args(self) -> list[str]:
        """Describe the rendered frames piped through stdin."""
        return [
            "-framerate", str(self.outputFPS),
            "-f", "rawvideo",
            "-pix_fmt", raw_pixel_format(self.hdr_mode),
            "-vcodec", "rawvideo",
            "-s", f"{self.outputWidth}x{self.outputHeight}",
            "-i", "-",
            "-r", str(self.outputFPS),
        ]

    def _hdr_input_args(self) -> list[str]:
        """Tag the raw frames with the source's primaries and transfer; FFmpeg ignores them as output options."""
        args = []
        if self.hdr_mode and self.color_primaries:
            args += ["-color_primaries", self.color_primaries]
        if self.hdr_mode and self.color_transfer:
            args += ["-color_trc", self.color_transfer]
        return args

    def _hdr_output_args(self) -> list[str]:
        """Convert RGB back to YUV with the source's matrix, and tag it."""
        return ["-colorspace", self.color_space] if self.hdr_mode and self.color_space else []

    def _mpv_command(self) -> list[str]:
        command = [
            self.ffmpeg_path, "-loglevel", "error",
            *self._hdr_input_args(),
            *self._raw_input_args(),
            *self._hdr_output_args(),
            "-f", "matroska",
            "-b:v", "15000k",
            "-crf", "0",
            "-af", f"atrim=start={self.start_time},asetpts=PTS-STARTPTS",
        ]
        if self.hdr_mode:
            command += ["-pix_fmt", self.pixelFormat]
        return [*command, "-"]

    def _benchmark_command(self) -> list[str]:
        return [
            self.ffmpeg_path, "-hide_banner", "-loglevel", "error", "-stats",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-video_size", f"{self.outputWidth}x{self.outputHeight}",
            "-pix_fmt", raw_pixel_format(self.hdr_mode),
            "-r", str(self.outputFPS),
            "-i", "-",
            "-benchmark",
            "-f", "null", "-",
        ]

    def _file_command(self) -> list[str]:
        command = [self.ffmpeg_path, "-loglevel", "error"]
        if not self.encoder_args:
            command += [*VIDEO_ENCODERS[self.video_encoder].input_args, *self._hdr_input_args()]
        command += self._raw_input_args()
        if self.slowmo_mode:
            log("Slowmo mode enabled, will not merge audio or subtitles.")
        else:
            command += self._source_stream_args()
        command += self.encoder_args or self._preset_args()
        command += self.output_args
        command.append(self.outputFile)
        if self.overwrite:
            command.append("-y")
        return command

    def _source_stream_args(self) -> list[str]:
        """Take audio and subtitles from the original file."""
        return [
            # Input options must precede the input they apply to.
            "-fflags", "+genpts",
            "-ss", str(self.start_time),
            "-t", str(self.end_time - self.start_time),
            "-i", self.inputFile,
            "-map", "0:v",
            "-map", "1:a?",
            *(["-map", "1:s?"] if self.merge_subtitles else []),
            # Output timestamp/interleave hygiene.
            "-avoid_negative_ts", "make_zero",
            "-muxpreload", "0",
            "-muxdelay", "0",
        ]

    def _preset_args(self) -> list[str]:
        video = VIDEO_ENCODERS[self.video_encoder]
        args = []
        if self.audio_encoder != "copy_audio":
            args += ["-b:a", self.audio_bitrate]
        args += [
            *video.output_args,
            video.quality_flag, str(self.crf),
            *AUDIO_ENCODERS[self.audio_encoder].output_args,
            *SUBTITLE_ENCODERS[self.subtitle_encoder].output_args,
        ]
        if self.hdr_mode:
            args += self._hdr_output_args()
            if self.video_encoder == "libx265" and self.color_transfer == "smpte2084":
                args += ["-x265-params", "hdr-opt=1"]
            elif self.video_encoder == "prores":
                args += ["-profile:v", "4", "-vendor", "ap10"]
        args += ["-pix_fmt", self.pixelFormat]
        # MP4/MOV: improve seekability by moving the moov atom to the front.
        if Path(self.outputFile).suffix.lower() in (".mp4", ".mov", ".m4v"):
            args += ["-movflags", "+faststart"]
        return args

    def write_out_frames(self):
        log("Rendering")
        start_time = time.time()
        try:
            while (frame := self.writeQueue.get()) is not None:
                self.writeProcess.stdin.buffer.write(frame)
            self.writeProcess.stdin.close()
            exit_code = self.writeProcess.wait()
            log(f"\nTime to complete render: {round(time.time() - start_time, 2)}")
        except Exception as e:
            log(str(e))
            self.onErroredExit()
        if exit_code != 0:
            self.onErroredExit()

    def onErroredExit(self):
        log("FFmpeg failed to render the video.")
        try:
            with open(self.ffmpeg_log_file, encoding="utf-8", errors="replace") as f:
                log("FULL FFMPEG LOG:\n" + f.read())
        except OSError as e:
            log(f"Failed to read FFmpeg log file: {e}")
        if self.video_encoder == "x264_vulkan":
            log("Vulkan encode failed, try restarting the render.")
            log("Make sure you have the latest drivers installed and your GPU supports vulkan encoding.")
        raise RuntimeError("FFmpeg failed to encode output video")

    def __del__(self):
        self.ffmpeg_log.close()


class MPVOutput:
    """Play the encoder's output in mpv with the source audio."""

    def __init__(self, writer: FFmpegWrite):
        self.writer = writer
        self.proc = None

    def command(self) -> list[str]:
        return [
            "mpv",
            f"--audio-file={self.writer.inputFile}",
            "--no-config",
            "--cache=yes",
            "--cache-secs=5",
            "--demuxer-max-bytes=500Mib",
            "--demuxer-readahead-secs=5",
            "--demuxer-seekable-cache=yes",
            "--stream-buffer-size=500MiB",
            "--hr-seek-framedrop=no",
            "-",
        ]

    def write_out_frames(self):
        with open("mpv_log.txt", "w") as f:
            self.proc = subprocess_popen_without_terminal(
                self.command(),
                stdin=self.writer.writeProcess.stdout,
                stderr=f,
                stdout=f,
            )
            self.writer.writeProcess.stdout.close()
            if self.proc.wait():
                raise RuntimeError("mpv failed")
