"""Whisper transcription with word timestamps + pyannote speaker diarization."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from . import Transcript, Utterance, Word


# ---------------------------------------------------------------------------
# Transcription backends (mlx-whisper preferred on Apple Silicon, else faster-whisper)
# ---------------------------------------------------------------------------


def _transcribe_mlx(audio_path: str, model_repo: str) -> dict[str, Any]:
    import mlx_whisper

    return mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model_repo,
        word_timestamps=True,
    )


def _transcribe_faster(audio_path: str, model_size: str, device: str) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device)
    segments_iter, info = model.transcribe(str(audio_path), word_timestamps=True)

    segments = []
    for seg in segments_iter:
        words = [
            {
                "word": w.word.strip(),
                "start": w.start,
                "end": w.end,
                "probability": w.probability,
            }
            for w in (seg.words or [])
        ]
        segments.append(
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
                "words": words,
            }
        )
    return {"segments": segments, "language": info.language}


def transcribe(
    audio_path: str | Path,
    *,
    backend: str = "auto",
    model: str = "mlx-community/whisper-large-v3-turbo",
    device: str = "auto",
) -> dict[str, Any]:
    """
    Run Whisper and return the raw result dict with word-level timestamps.

    backend : "mlx" | "faster" | "auto"
        "auto" tries mlx first (Apple Silicon), then faster-whisper.
    model   : HF repo for mlx-whisper *or* size string for faster-whisper.
    """
    audio_path = str(Path(audio_path).resolve())

    if backend in ("auto", "mlx"):
        try:
            return _transcribe_mlx(audio_path, model)
        except ImportError:
            if backend == "mlx":
                raise
        except Exception as exc:
            warnings.warn(f"mlx-whisper failed ({exc}); falling back to faster-whisper")

    faster_size = model if "/" not in model else "large-v3"
    return _transcribe_faster(audio_path, faster_size, device)


# ---------------------------------------------------------------------------
# Speaker diarization (pyannote.audio — optional)
# ---------------------------------------------------------------------------


def diarize(
    audio_path: str | Path,
    hf_token: str | None = None,
    num_speakers: int = 2,
) -> list[tuple[float, float, str]]:
    """
    Return list of (start, end, speaker_label) from pyannote.audio.

    Falls back to a single-speaker passthrough when pyannote is unavailable.
    """
    if hf_token is None:
        warnings.warn(
            "No HuggingFace token — skipping pyannote diarization. "
            "All speech attributed to SPEAKER_0. "
            "Set HF_TOKEN env var or pass --hf-token for real diarization."
        )
        return []

    from pyannote.audio import Pipeline as PyannotePipeline

    pipeline = PyannotePipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    result = pipeline(
        str(Path(audio_path).resolve()),
        num_speakers=num_speakers,
    )
    return [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in result.itertracks(yield_label=True)
    ]


# ---------------------------------------------------------------------------
# Combine transcription + diarization → Transcript
# ---------------------------------------------------------------------------


def _assign_speakers(
    words_raw: list[dict[str, Any]],
    diarization: list[tuple[float, float, str]],
) -> list[Word]:
    """Assign a speaker label to each word via max-overlap with diarization segments."""
    if not diarization:
        return [
            Word(
                text=w["word"].strip(),
                start=w["start"],
                end=w["end"],
                speaker="SPEAKER_0",
                confidence=w.get("probability", 1.0),
            )
            for w in words_raw
        ]

    dia = np.array([(s, e) for s, e, _ in diarization])
    labels = [lbl for _, _, lbl in diarization]

    words: list[Word] = []
    for w in words_raw:
        ws, we = w["start"], w["end"]
        overlap_start = np.maximum(dia[:, 0], ws)
        overlap_end = np.minimum(dia[:, 1], we)
        overlaps = np.maximum(overlap_end - overlap_start, 0.0)
        best = int(np.argmax(overlaps))
        speaker = labels[best] if overlaps[best] > 0 else "UNKNOWN"
        words.append(
            Word(
                text=w["word"].strip(),
                start=ws,
                end=we,
                speaker=speaker,
                confidence=w.get("probability", 1.0),
            )
        )
    return words


def _segment_utterances(words: list[Word], max_gap: float = 1.5) -> list[Utterance]:
    """Group consecutive same-speaker words into utterances, splitting on speaker change or long gap."""
    if not words:
        return []

    utterances: list[Utterance] = []
    current: list[Word] = [words[0]]

    for w in words[1:]:
        prev = current[-1]
        gap = w.start - prev.end
        if w.speaker != prev.speaker or gap > max_gap:
            utterances.append(
                Utterance(
                    words=list(current),
                    speaker=current[0].speaker or "UNKNOWN",
                    start=current[0].start,
                    end=current[-1].end,
                )
            )
            current = [w]
        else:
            current.append(w)

    if current:
        utterances.append(
            Utterance(
                words=list(current),
                speaker=current[0].speaker or "UNKNOWN",
                start=current[0].start,
                end=current[-1].end,
            )
        )
    return utterances


def build_transcript(
    audio_path: str | Path,
    *,
    backend: str = "auto",
    whisper_model: str = "mlx-community/whisper-large-v3-turbo",
    hf_token: str | None = None,
    num_speakers: int = 2,
    device: str = "auto",
) -> Transcript:
    """Full pipeline: transcribe → diarize → build structured Transcript."""
    import wave

    audio_path = Path(audio_path).resolve()
    with wave.open(str(audio_path), "rb") as wf:
        audio_duration = wf.getnframes() / wf.getframerate()

    print(f"[transcribe] Transcribing {audio_path.name} ({audio_duration:.1f}s) ...")
    raw = transcribe(audio_path, backend=backend, model=whisper_model, device=device)
    language = raw.get("language", "en")

    all_words_raw: list[dict] = []
    for seg in raw.get("segments", []):
        all_words_raw.extend(seg.get("words", []))

    if not all_words_raw:
        raise RuntimeError("Whisper returned no words — check audio quality or model")

    print(f"[transcribe] {len(all_words_raw)} words detected ({language})")
    print(f"[transcribe] Running speaker diarization ...")
    dia_segments = diarize(audio_path, hf_token=hf_token, num_speakers=num_speakers)

    words = _assign_speakers(all_words_raw, dia_segments)
    utterances = _segment_utterances(words)

    print(
        f"[transcribe] {len(utterances)} utterances across "
        f"{len({w.speaker for w in words})} speaker(s)"
    )

    return Transcript(
        utterances=utterances,
        words=words,
        language=language,
        audio_duration=audio_duration,
    )
