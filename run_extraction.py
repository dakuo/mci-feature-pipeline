#!/usr/bin/env python3
"""CLI entry point for MCI feature extraction."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract speech, linguistic, and facial features from clinical interview recordings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Single video (minimal — no diarization, no video)
  python run_extraction.py ~/Downloads/participate_test.mp4 --skip-video

  # Full pipeline with speaker diarization
  python run_extraction.py ~/Downloads/participate_test.mp4 --hf-token hf_xxxxx

  # Batch: all .mp4 files in a folder
  python run_extraction.py ~/recordings/ -o ~/mci_results/

  # Faster: skip emotion recognition (saves ~3x time on video)
  python run_extraction.py video.mp4 --no-emotion
""",
    )

    parser.add_argument(
        "input",
        help="Video file (.mp4) or directory of videos to process",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output",
        help="Directory for extracted features (default: ./output)",
    )
    parser.add_argument(
        "--whisper-backend",
        choices=["auto", "mlx", "faster"],
        default="auto",
        help="Transcription backend (default: auto — prefers mlx on Apple Silicon)",
    )
    parser.add_argument(
        "--whisper-model",
        default="mlx-community/whisper-large-v3-turbo",
        help="Whisper model (HF repo for mlx, size for faster-whisper)",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace token for pyannote speaker diarization "
        "(or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=2,
        help="Expected number of speakers (default: 2)",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=2.0,
        help="Frames per second to sample for facial analysis (default: 2.0)",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip video/facial feature extraction entirely",
    )
    parser.add_argument(
        "--no-emotion",
        action="store_true",
        help="Skip DeepFace emotion recognition (faster video processing)",
    )
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_trf",
        help="spaCy model for NLP features (default: en_core_web_trf)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device for whisper (auto/cpu/cuda)",
    )

    args = parser.parse_args()

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    input_path = Path(args.input).expanduser().resolve()

    if input_path.is_file():
        video_files = [input_path]
    elif input_path.is_dir():
        video_files = sorted(input_path.glob("*.mp4"))
        if not video_files:
            print(f"No .mp4 files found in {input_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(video_files)} video(s) in {input_path}")
    else:
        print(f"Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    from mci_features.pipeline import run

    for video_path in video_files:
        run(
            video_path,
            output_dir=args.output_dir,
            whisper_backend=args.whisper_backend,
            whisper_model=args.whisper_model,
            hf_token=hf_token,
            num_speakers=args.num_speakers,
            video_sample_fps=args.video_fps,
            run_emotion=not args.no_emotion,
            skip_video=args.skip_video,
            spacy_model=args.spacy_model,
            device=args.device,
        )

    print("\nAll done.")


if __name__ == "__main__":
    main()
