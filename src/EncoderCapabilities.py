"""Encoder choices shared by validation and the editor."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderSpec:
    quality: str | None
    maximum: int
    presets: tuple[str, ...]
    pixels: tuple[str, ...]
    containers: tuple[str, ...]


SPEEDS = tuple('ultrafast superfast veryfast faster fast medium slow slower veryslow'.split())
PIXELS = ('yuv420p', 'yuv420p10le', 'yuv422p', 'yuv422p10le', 'yuv444p', 'yuv444p10le')
ENCODERS = {
    'libx264': EncoderSpec('CRF', 51, SPEEDS, PIXELS, ('mkv', 'mp4', 'mov')),
    'libx265': EncoderSpec('CRF', 51, SPEEDS, PIXELS, ('mkv', 'mp4', 'mov')),
    'libvpx-vp9': EncoderSpec('CRF', 63, tuple(map(str, range(6))), PIXELS, ('mkv', 'webm')),
    'libsvtav1': EncoderSpec('CRF', 63, tuple(map(str, range(14))), ('yuv420p', 'yuv420p10le'), ('mkv', 'mp4', 'webm')),
    **{name: EncoderSpec('CQ', 51, tuple(f'p{i}' for i in range(1, 8)),
                        ('yuv420p',) if name == 'h264_nvenc' else ('yuv420p', 'p010le'), ('mkv', 'mp4', 'mov'))
       for name in ('h264_nvenc', 'hevc_nvenc', 'av1_nvenc')},
    'prores_ks': EncoderSpec(None, 0, (), ('yuv422p10le', 'yuv444p10le'), ('mov', 'mkv')),
    'ffv1': EncoderSpec(None, 0, (), PIXELS, ('mkv',)),
    'utvideo': EncoderSpec(None, 0, (), ('yuv420p', 'yuv422p', 'yuv444p'), ('mkv', 'avi')),
}


def encoder_defaults(codec):
    from .GenerateFFMpegCommand import EncodingSettings
    spec = ENCODERS[codec]
    preset = 'medium' if 'medium' in spec.presets else ('p4' if 'p4' in spec.presets else (spec.presets[0] if spec.presets else None))
    return EncodingSettings(codec=codec, quality=18 if spec.quality else None,
                            preset=preset, profile=3 if codec == 'prores_ks' else None,
                            pixel_format=spec.pixels[0])


def validate_container(encoding, container):
    if container not in ENCODERS[encoding.codec].containers:
        raise ValueError(f'{encoding.codec} は {container} コンテナに対応していません')
    # Copy requires source stream inspection; MKV accepts the supported input streams.
    if container != 'mkv' and (encoding.audio_codec == 'copy' or encoding.subtitle_codec == 'copy'):
        raise ValueError('音声・字幕コピーは MKV を選択してください。他のコンテナでは変換を指定してください')
    if container == 'webm' and (encoding.audio_codec not in ('libopus', 'libvorbis', 'none') or encoding.subtitle_codec not in ('webvtt', 'none')):
        raise ValueError('WebM は Opus/Vorbis 音声と WebVTT 字幕を指定してください')
    if container in ('mp4', 'mov') and encoding.subtitle_codec not in ('mov_text', 'none'):
        raise ValueError('MP4/MOV の字幕は mov_text を指定してください')
    if container in ('mp4', 'mov') and encoding.audio_codec not in ('aac', 'none'):
        raise ValueError('MP4/MOV の音声は AAC を指定してください')
    if container == 'mkv' and encoding.subtitle_codec == 'mov_text':
        raise ValueError('MKV の字幕は SRT または WebVTT を指定してください')
    if container == 'avi' and (encoding.audio_codec not in ('pcm_s16le', 'none') or encoding.subtitle_codec != 'none'):
        raise ValueError('AVI は PCM 音声・字幕なしを指定してください')
