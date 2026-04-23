#!/usr/bin/env python3
"""python -m mci_features entrypoint."""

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
  python -m mci_features ~/Downloads/participate_test.mp4 --skip-video
  python -m mci_features ~/Downloads/participate_test.mp4 --hf-token hf_xxxxx
  python -m mci_features ~/recordings/ -o ~/mci_results/
  python -m mci_features video.mp4 --no-emotion
""",
    )

    parser.add_argument("input", help="Video file (.mp4) or directory of videos")
    parser.add_argument("-o", "--output-dir", default="output")
    parser.add_argument(
        "--whisper-backend", choices=["auto", "mlx", "faster"], default="auto"
    )
    parser.add_argument(
        "--whisper-model", default="mlx-community/whisper-large-v3-turbo"
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace token for pyannote speaker diarization (or set HF_TOKEN env var)",
    )
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--no-emotion", action="store_true")
    parser.add_argument("--spacy-model", default="en_core_web_trf")
    parser.add_argument("--device", default="auto")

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

    from .pipeline import run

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
