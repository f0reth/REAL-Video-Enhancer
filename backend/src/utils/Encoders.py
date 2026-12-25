"""FFmpeg arguments for each encoder preset."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Encoder:
    output_args: tuple[str, ...]
    input_args: tuple[str, ...] = ()
    quality_flag: str = "-crf"  # video encoders only


_CUDA = ("-hwaccel", "cuda", "-hwaccel_output_format", "cuda")
_VAAPI = ("-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi")
_VULKAN = ("-init_hw_device", "vulkan=vkdev:0", "-filter_hw_device", "vkdev")

VIDEO_ENCODERS = {
    "libx264": Encoder(("-c:v", "libx264")),
    "libx265": Encoder(("-c:v", "libx265")),
    "vp9": Encoder(("-c:v", "libvpx-vp9"), quality_flag="-cq:v"),
    "av1": Encoder(("-c:v", "libsvtav1")),
    "prores": Encoder(("-c:v", "prores_ks")),
    "ffv1": Encoder(("-c:v", "ffv1")),
    "x264_vulkan": Encoder(("-filter:v", "format=nv12,hwupload", "-c:v", "h264_vulkan"), _VULKAN),
    "x264_nvenc": Encoder(("-c:v", "h264_nvenc"), _CUDA, "-cq:v"),
    "x265_nvenc": Encoder(("-c:v", "hevc_nvenc"), _CUDA, "-cq:v"),
    "av1_nvenc": Encoder(("-c:v", "av1_nvenc"), _CUDA, "-cq:v"),
    "x264_vaapi": Encoder(("-rc_mode", "CQP", "-c:v", "h264_vaapi"), _VAAPI, "-qp"),
    "x265_vaapi": Encoder(("-rc_mode", "CQP", "-c:v", "hevc_vaapi"), _VAAPI, "-qp"),
    "av1_vaapi": Encoder(("-rc_mode", "CQP", "-c:v", "av1_vaapi"), _VAAPI, "-qp"),
}

AUDIO_ENCODERS = {
    "aac": Encoder(("-c:a", "aac")),
    "libmp3lame": Encoder(("-c:a", "libmp3lame")),
    "opus": Encoder(("-c:a", "libopus")),
    "copy_audio": Encoder(("-c:a", "copy")),
}

SUBTITLE_ENCODERS = {
    "srt": Encoder(("-c:s", "srt")),
    "ass": Encoder(("-c:s", "ass")),
    "webvtt": Encoder(("-c:s", "webvtt")),
    "copy_subtitle": Encoder(("-c:s", "copy")),
}
