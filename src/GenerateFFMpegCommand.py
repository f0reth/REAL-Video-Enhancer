"""Structured encode settings and pure FFmpeg argument generation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EncodingSettings:
    codec: str = "libx264"
    quality: int | None = 18
    preset: str | None = "medium"
    profile: int | None = None
    pixel_format: str = "yuv420p"
    audio_codec: str = "copy"
    audio_bitrate: str = "192k"
    subtitle_codec: str = "copy"
    color_space: str | None = None
    color_primaries: str | None = None
    color_transfer: str | None = None
    lossless: bool = False
    hdr: bool = False

    def validate(self):
        from .EncoderCapabilities import ENCODERS
        spec = ENCODERS.get(self.codec)
        if spec is None:
            raise ValueError(f"Unsupported encoder: {self.codec}")
        if self.pixel_format not in spec.pixels:
            raise ValueError(f"{self.codec}: unsupported pixel format {self.pixel_format}")
        if spec.quality and (self.quality is None or not 0 <= self.quality <= spec.maximum):
            raise ValueError(f"{spec.quality}: 0–{spec.maximum} required")
        if self.preset is not None and self.preset not in spec.presets:
            raise ValueError(f"{self.codec}: unsupported speed {self.preset}")
        if self.audio_codec not in ('copy', 'aac', 'libopus', 'libvorbis', 'flac', 'pcm_s16le', 'none'):
            raise ValueError('Unsupported audio codec')
        if self.subtitle_codec not in ('copy', 'mov_text', 'srt', 'webvtt', 'none'):
            raise ValueError('Unsupported subtitle codec')
        if self.codec == "prores_ks" and self.profile not in range(6):
            raise ValueError("ProRes requires profile 0-5")


def build_encoder_command(settings: EncodingSettings):
    settings.validate()
    command = ["-c:v", settings.codec]
    if settings.codec == "prores_ks":
        command += ["-profile:v", str(settings.profile)]
    elif settings.codec not in ("ffv1", "utvideo"):
        mode = "-cq:v" if settings.codec.endswith("_nvenc") else "-crf"
        command += [mode, str(settings.quality)]
        if settings.preset is not None:
            command += ["-cpu-used" if settings.codec == "libvpx-vp9" else "-preset", settings.preset]
    if settings.lossless:
        if settings.codec == "libx264":
            command += ["-qp", "0"]
        elif settings.codec == "libx265":
            command += ["-x265-params", "lossless=1:hdr-opt=1" if settings.hdr else "lossless=1"]
        elif settings.codec == "libvpx-vp9":
            command += ["-lossless", "1"]
    if settings.hdr and settings.codec == "libx265" and not settings.lossless:
        command += ["-x265-params", "hdr-opt=1"]
    command += ["-pix_fmt", settings.pixel_format]
    command += ['-an'] if settings.audio_codec == 'none' else ['-c:a', settings.audio_codec]
    command += ['-sn'] if settings.subtitle_codec == 'none' else ['-c:s', settings.subtitle_codec]
    if settings.audio_codec not in ("copy", 'none'):
        command += ["-b:a", settings.audio_bitrate]
    for flag, value in (("-colorspace", settings.color_space), ("-color_primaries", settings.color_primaries), ("-color_trc", settings.color_transfer)):
        if value is not None:
            command += [flag, value]
    return command
