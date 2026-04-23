"""
MCI Feature Extraction Pipeline
================================
Extracts speech, linguistic, and facial features from clinical interview
recordings for longitudinal Mild Cognitive Impairment tracking.

Modules
-------
audio_extract    – FFmpeg-based audio extraction from video
transcribe       – Whisper transcription + pyannote speaker diarization
speech_features  – Temporal / fluency features (pauses, WPM, fillers)
nlp_features     – Semantic / syntactic features (POS rates, clause density, TTR)
video_features   – Facial emotion, head pose, gaze, blink rate
pipeline         – End-to-end orchestrator
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ── Shared data models passed between modules ──────────────────────────


@dataclass
class Word:
    """Single word with timing and optional speaker label."""

    text: str
    start: float  # seconds
    end: float  # seconds
    speaker: str | None = None
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Utterance:
    """Contiguous speech from one speaker."""

    words: list[Word]
    speaker: str
    start: float
    end: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def word_count(self) -> int:
        return len(self.words)


@dataclass
class Transcript:
    """Full diarized, word-timestamped transcript."""

    utterances: list[Utterance]
    words: list[Word]
    language: str
    audio_duration: float  # total audio length in seconds

    def words_by_speaker(self, speaker: str) -> list[Word]:
        return [w for w in self.words if w.speaker == speaker]

    def utterances_by_speaker(self, speaker: str) -> list[Utterance]:
        return [u for u in self.utterances if u.speaker == speaker]

    @property
    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for u in self.utterances:
            seen.setdefault(u.speaker, None)
        return list(seen)

    def full_text(self, speaker: str | None = None) -> str:
        utts = self.utterances_by_speaker(speaker) if speaker else self.utterances
        return " ".join(u.text for u in utts)


@dataclass
class FaceFrame:
    """Per-frame facial analysis for one detected face."""

    frame_idx: int
    timestamp: float  # seconds into video
    face_id: int  # track id within video (0 = left, 1 = right, etc.)
    bbox: tuple[int, int, int, int]  # x, y, w, h
    emotions: dict[str, float] = field(default_factory=dict)
    dominant_emotion: str = "unknown"
    head_yaw: float = 0.0  # degrees, + = looking right
    head_pitch: float = 0.0  # degrees, + = looking up
    head_roll: float = 0.0  # degrees
    eye_aspect_ratio: float = 0.0
    is_blinking: bool = False
    looking_away: bool = False
