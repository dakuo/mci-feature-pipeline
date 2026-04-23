"""Temporal, fluency, and speech-rate features derived from word timestamps."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from . import Transcript, Utterance, Word

FILLER_WORDS = frozenset(
    {
        "um",
        "uh",
        "uh-huh",
        "uhm",
        "umm",
        "er",
        "err",
        "ah",
        "ahh",
        "hmm",
        "hm",
        "mm",
        "mhm",
        "mm-hmm",
        "like",
        "right",
        "okay",
        "ok",
        "so",
        "well",
        "yeah",
        "yep",
        "you know",
        "i mean",
        "sort of",
        "kind of",
    }
)

PAUSE_SHORT = 0.25  # seconds — micro-pause threshold
PAUSE_MEDIUM = 0.75  # seconds — short pause threshold
PAUSE_LONG = 2.0  # seconds — long / hesitation threshold


@dataclass
class SpeechFeatures:
    """Temporal and fluency features for one speaker."""

    speaker: str

    # duration
    total_speech_sec: float = 0.0
    total_silence_sec: float = 0.0
    phonation_ratio: float = 0.0

    # rate
    word_count: int = 0
    words_per_minute: float = 0.0
    syllables_per_second: float = 0.0

    # pauses (within-speaker gaps between consecutive words)
    pause_count: int = 0
    pause_total_sec: float = 0.0
    pause_mean_sec: float = 0.0
    pause_median_sec: float = 0.0
    pause_max_sec: float = 0.0
    pause_std_sec: float = 0.0
    pause_short_count: int = 0  # < 0.25 s
    pause_medium_count: int = 0  # 0.25 – 0.75 s
    pause_long_count: int = 0  # 0.75 – 2.0 s
    pause_vlong_count: int = 0  # > 2.0 s

    # turn-taking
    turn_count: int = 0
    mean_turn_duration_sec: float = 0.0

    # response latency (gap between other speaker's last word and this speaker's first word per turn)
    response_latencies: list[float] = field(default_factory=list)
    mean_response_latency_sec: float = 0.0
    median_response_latency_sec: float = 0.0

    # fluency
    filler_count: int = 0
    filler_rate: float = 0.0  # fillers / total words
    repetition_count: int = 0  # immediate word repetitions
    repetition_rate: float = 0.0
    incomplete_sentence_count: int = 0
    revision_count: int = 0  # self-corrections (approximated)


def _estimate_syllables(word: str) -> int:
    """Rough English syllable count via vowel-cluster heuristic."""
    word = word.lower().strip(".,!?;:'\"()-")
    if not word:
        return 0
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def _detect_fillers(words: list[Word]) -> int:
    count = 0
    texts = [w.text.lower().strip(".,!?;:'\"()-") for w in words]
    for i, t in enumerate(texts):
        if t in FILLER_WORDS:
            count += 1
        if i < len(texts) - 1:
            bigram = f"{t} {texts[i + 1]}"
            if bigram in FILLER_WORDS:
                count += 1
    return count


def _detect_repetitions(words: list[Word]) -> int:
    """Count immediate single-word repetitions (e.g., 'the the table')."""
    count = 0
    texts = [w.text.lower().strip(".,!?;:'\"()-") for w in words]
    for i in range(1, len(texts)):
        if texts[i] == texts[i - 1] and len(texts[i]) > 1:
            count += 1
    return count


def _detect_revisions(words: list[Word]) -> int:
    """Approximate self-corrections: word followed by 'no', 'I mean', 'sorry', then a different word."""
    revision_markers = {"no", "i mean", "sorry", "wait", "rather"}
    count = 0
    texts = [w.text.lower().strip(".,!?;:'\"()-") for w in words]
    for i in range(1, len(texts)):
        if texts[i] in revision_markers:
            count += 1
        if i < len(texts) - 1:
            bigram = f"{texts[i]} {texts[i + 1]}"
            if bigram in revision_markers:
                count += 1
    return count


def _compute_pauses(words: list[Word]) -> list[float]:
    """Return inter-word gaps (seconds) for consecutive words from the same speaker."""
    pauses: list[float] = []
    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        if gap > 0.01:
            pauses.append(gap)
    return pauses


def extract_speech_features(
    transcript: Transcript,
    speaker: str,
) -> SpeechFeatures:
    """Compute all speech / fluency features for one speaker."""
    import numpy as np

    words = transcript.words_by_speaker(speaker)
    utterances = transcript.utterances_by_speaker(speaker)
    feats = SpeechFeatures(speaker=speaker)

    if not words:
        return feats

    feats.word_count = len(words)
    feats.total_speech_sec = sum(w.duration for w in words)
    feats.turn_count = len(utterances)

    speaker_span = words[-1].end - words[0].start
    feats.total_silence_sec = max(speaker_span - feats.total_speech_sec, 0.0)
    feats.phonation_ratio = (
        feats.total_speech_sec / speaker_span if speaker_span > 0 else 0.0
    )

    speech_minutes = feats.total_speech_sec / 60.0
    feats.words_per_minute = (
        feats.word_count / speech_minutes if speech_minutes > 0 else 0.0
    )

    total_syllables = sum(_estimate_syllables(w.text) for w in words)
    feats.syllables_per_second = (
        total_syllables / feats.total_speech_sec if feats.total_speech_sec > 0 else 0.0
    )

    if utterances:
        turn_durations = [u.duration for u in utterances]
        feats.mean_turn_duration_sec = float(np.mean(turn_durations))

    # pauses
    pauses = _compute_pauses(words)
    if pauses:
        pa = np.array(pauses)
        feats.pause_count = len(pauses)
        feats.pause_total_sec = float(pa.sum())
        feats.pause_mean_sec = float(pa.mean())
        feats.pause_median_sec = float(np.median(pa))
        feats.pause_max_sec = float(pa.max())
        feats.pause_std_sec = float(pa.std())
        feats.pause_short_count = int((pa < PAUSE_SHORT).sum())
        feats.pause_medium_count = int(
            ((pa >= PAUSE_SHORT) & (pa < PAUSE_MEDIUM)).sum()
        )
        feats.pause_long_count = int(((pa >= PAUSE_MEDIUM) & (pa < PAUSE_LONG)).sum())
        feats.pause_vlong_count = int((pa >= PAUSE_LONG).sum())

    # response latencies: gap between previous speaker's last word and this speaker's first word per turn
    all_words = transcript.words
    for utt in utterances:
        first_word = utt.words[0]
        first_idx = next((i for i, w in enumerate(all_words) if w is first_word), None)
        if first_idx is not None and first_idx > 0:
            prev_word = all_words[first_idx - 1]
            if prev_word.speaker != speaker:
                latency = first_word.start - prev_word.end
                if 0 < latency < 30:
                    feats.response_latencies.append(latency)

    if feats.response_latencies:
        lat = np.array(feats.response_latencies)
        feats.mean_response_latency_sec = float(lat.mean())
        feats.median_response_latency_sec = float(np.median(lat))

    # fluency markers
    feats.filler_count = _detect_fillers(words)
    feats.filler_rate = (
        feats.filler_count / feats.word_count if feats.word_count else 0.0
    )
    feats.repetition_count = _detect_repetitions(words)
    feats.repetition_rate = (
        feats.repetition_count / feats.word_count if feats.word_count else 0.0
    )
    feats.revision_count = _detect_revisions(words)

    # incomplete sentences: utterances that end without sentence-final punctuation
    for utt in utterances:
        last_word = utt.words[-1].text.strip()
        if last_word and last_word[-1] not in ".!?":
            feats.incomplete_sentence_count += 1

    return feats
