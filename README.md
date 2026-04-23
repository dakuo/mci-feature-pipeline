# MCI Feature Extraction Pipeline

Automated extraction of speech, linguistic, and facial features from clinical interview video recordings for longitudinal tracking of Mild Cognitive Impairment (MCI) progression.

Built for a study design where a clinical expert interviews an MCI patient via Zoom weekly over one year, producing ~52 sessions whose features are correlated with diagnosis staging.

## Extracted Features

### Speech & Temporal (per speaker)

| Feature | MCI Relevance |
|---|---|
| Words per minute / syllables per second | Speech rate slows with MCI progression |
| Pause count, mean, median, max, std | Pause frequency and duration increase in MCI |
| Pause bins (micro / short / long / very long) | Long hesitation pauses are a key MCI marker |
| Response latency (inter-speaker gap) | Slower turn-taking response in MCI |
| Filler word count and rate | "um", "uh", "you know" — increase with word-finding difficulty |
| Repetition count and rate | Immediate word repetitions (e.g., "the the") |
| Revision count | Self-corrections ("no, I mean…") |
| Phonation ratio | Speaking-time fraction drops in MCI |

### Semantic & Syntactic (per speaker)

| Feature | MCI Relevance |
|---|---|
| Type-token ratio, MATTR-50 | Lexical diversity decreases in MCI |
| Brunet's Index, Honoré's Statistic | Vocabulary richness measures |
| Noun / verb / adjective / adverb rates | POS distribution shifts in MCI |
| Light verb rate | Overuse of vague verbs ("be", "have", "do") as word-finding compensation |
| Indefinite pronoun rate | "thing", "something", "stuff" — proxy for word-finding difficulty |
| Clause density | Clauses per sentence — syntactic simplification in MCI |
| Mean dependency distance | Shorter dependencies reflect simpler sentence structure |
| Subordination ratio | Fewer subordinate clauses in MCI |
| Propositional density / idea density | Information content per word |
| Flesch reading ease / Kincaid grade | Overall language complexity |
| Named entity rate | Proper name retrieval |

### Video & Facial (per detected face)

| Feature | Description |
|---|---|
| Emotion distribution | Per-frame emotion probabilities aggregated across session |
| Dominant emotion | Most frequent emotion |
| Head pose (yaw / pitch / roll) mean and std | Head movement patterns |
| Looking-away ratio | Fraction of frames with head yaw > 25° |
| Blink rate per minute | Eye-blink frequency |
| Expressiveness | Standard deviation of emotion scores |

## Installation

```bash
git clone https://github.com/dakuo/mci-feature-pipeline.git
cd mci-feature-pipeline

pip install -r requirements.txt
python -m spacy download en_core_web_sm        # lightweight
# python -m spacy download en_core_web_trf     # higher accuracy (recommended for research)
```

**System requirement:** [FFmpeg](https://ffmpeg.org/) must be on your `PATH`.

### Optional: Speaker Diarization

Speaker diarization (separating interviewer vs. patient) requires a free [HuggingFace token](https://huggingface.co/settings/tokens) and accepting the [pyannote model terms](https://huggingface.co/pyannote/speaker-diarization-3.1).

```bash
pip install pyannote.audio
export HF_TOKEN="hf_your_token"
```

## Usage

```bash
# Audio + NLP features only (fastest)
python -m mci_features ~/Downloads/interview.mp4 --skip-video

# Full pipeline (audio + NLP + video facial features)
python -m mci_features ~/Downloads/interview.mp4

# With speaker diarization
python -m mci_features ~/Downloads/interview.mp4 --hf-token $HF_TOKEN

# Batch: process all .mp4 files in a directory
python -m mci_features ~/recordings/ -o ~/mci_results/

# Skip emotion detection for faster video processing
python -m mci_features ~/Downloads/interview.mp4 --no-emotion
```

## Output

Each run produces three files in the output directory:

| File | Description |
|---|---|
| `*_transcript.txt` | Human-readable diarized transcript with timestamps |
| `*_features.json` | Full nested feature set (all speakers + video) |
| `*_features_flat.csv` | **One row per session** — ready for longitudinal analysis |

The flat CSV is designed so each weekly session appends one row. Import into R, SPSS, or pandas for correlation with MCI staging.

### Example JSON structure

```json
{
  "session_info": {
    "video_name": "session_week01.mp4",
    "audio_duration_sec": 1847.3,
    "speakers": ["SPEAKER_0", "SPEAKER_1"]
  },
  "speakers": {
    "SPEAKER_0": {
      "speech": { "words_per_minute": 142.3, "pause_mean_sec": 0.34, "..." : "..." },
      "nlp": { "type_token_ratio": 0.61, "clause_density": 1.82, "..." : "..." }
    }
  },
  "video_features": {
    "face_0": { "dominant_emotion": "neutral", "looking_away_ratio": 0.12, "..." : "..." }
  }
}
```

## Project Structure

```
mci_feature_pipeline/
├── requirements.txt
├── run_extraction.py              # standalone entry point
└── mci_features/
    ├── __init__.py                # Word, Utterance, Transcript, FaceFrame dataclasses
    ├── __main__.py                # python -m mci_features entry point
    ├── audio_extract.py           # ffmpeg → 16 kHz mono WAV
    ├── transcribe.py              # mlx-whisper / faster-whisper + pyannote diarization
    ├── speech_features.py         # temporal and fluency features
    ├── nlp_features.py            # semantic, syntactic, and lexical features
    ├── video_features.py          # MediaPipe face mesh + DeepFace emotion
    └── pipeline.py                # orchestrator → JSON + flat CSV
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--whisper-backend` | `auto` | `mlx` (Apple Silicon) / `faster` / `auto` |
| `--whisper-model` | `mlx-community/whisper-large-v3-turbo` | HF repo or model size |
| `--hf-token` | `$HF_TOKEN` | HuggingFace token for speaker diarization |
| `--num-speakers` | `2` | Expected speaker count |
| `--video-fps` | `2.0` | Frames/sec to sample for facial analysis |
| `--skip-video` | off | Skip all video/facial feature extraction |
| `--no-emotion` | off | Skip DeepFace emotion (faster video pass) |
| `--spacy-model` | `en_core_web_trf` | spaCy model (`en_core_web_sm` for speed) |
| `-o` | `./output` | Output directory |

## Transcription Backend

On Apple Silicon Macs the pipeline uses [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) by default for hardware-accelerated transcription. On other platforms it falls back to [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## License

MIT
