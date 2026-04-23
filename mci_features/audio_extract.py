"""Extract audio from video files using FFmpeg."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def extract_audio(
    video_path: str | Path,
    output_path: str | Path | None = None,
    sample_rate: int = 16_000,
    mono: bool = True,
) -> Path:
    """
    Extract audio from a video file as 16 kHz mono WAV (speech-processing default).

    Parameters
    ----------
    video_path : path to source video
    output_path : where to write .wav (default: alongside video with .wav extension)
    sample_rate : target sample rate in Hz
    mono : downmix to single channel

    Returns
    -------
    Path to the extracted .wav file.
    """
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_path is None:
        output_path = video_path.with_suffix(".wav")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",  # drop video
        "-acodec",
        "pcm_s16le",  # 16-bit PCM
        "-ar",
        str(sample_rate),
        "-ac",
        "1" if mono else "2",
        str(output_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode})")

    print(
        f"[audio] Extracted {output_path}  "
        f"({output_path.stat().st_size / 1_048_576:.1f} MB, "
        f"{sample_rate} Hz, {'mono' if mono else 'stereo'})"
    )
    return output_path
