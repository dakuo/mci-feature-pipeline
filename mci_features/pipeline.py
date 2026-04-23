"""End-to-end pipeline: video → audio → transcript → features → JSON + CSV."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .audio_extract import extract_audio
from .nlp_features import NLPFeatures, extract_nlp_features
from .speech_features import SpeechFeatures, extract_speech_features
from .transcribe import build_transcript
from .video_features import FaceAggregatedFeatures


def run(
    video_path: str | Path,
    output_dir: str | Path = "output",
    *,
    whisper_backend: str = "auto",
    whisper_model: str = "mlx-community/whisper-large-v3-turbo",
    hf_token: str | None = None,
    num_speakers: int = 2,
    video_sample_fps: float = 2.0,
    run_emotion: bool = True,
    skip_video: bool = False,
    spacy_model: str = "en_core_web_trf",
    device: str = "auto",
) -> dict:
    video_path = Path(video_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    t0 = time.time()
    print(f"\n{'=' * 70}")
    print(f"  MCI Feature Extraction — {video_path.name}")
    print(f"{'=' * 70}\n")

    # ── 1. Extract audio ────────────────────────────────────────────────
    audio_path = output_dir / f"{stem}.wav"
    extract_audio(video_path, audio_path)

    # ── 2. Transcribe + diarize ─────────────────────────────────────────
    transcript = build_transcript(
        audio_path,
        backend=whisper_backend,
        whisper_model=whisper_model,
        hf_token=hf_token,
        num_speakers=num_speakers,
        device=device,
    )

    # save human-readable transcript
    transcript_path = output_dir / f"{stem}_transcript.txt"
    with open(transcript_path, "w") as f:
        for utt in transcript.utterances:
            f.write(f"[{utt.start:7.2f}s - {utt.end:7.2f}s] {utt.speaker}:\n")
            f.write(f"  {utt.text}\n\n")
    print(f"[pipeline] Transcript saved → {transcript_path}")

    # ── 3. Speech features per speaker ──────────────────────────────────
    speech_feats: dict[str, SpeechFeatures] = {}
    for spk in transcript.speakers:
        speech_feats[spk] = extract_speech_features(transcript, spk)
        print(
            f"[pipeline] {spk}: {speech_feats[spk].words_per_minute:.0f} WPM, "
            f"{speech_feats[spk].pause_count} pauses, "
            f"{speech_feats[spk].filler_count} fillers"
        )

    # ── 4. NLP features per speaker ─────────────────────────────────────
    nlp_feats: dict[str, NLPFeatures] = {}
    for spk in transcript.speakers:
        nlp_feats[spk] = extract_nlp_features(transcript, spk, spacy_model=spacy_model)
        print(
            f"[pipeline] {spk}: TTR={nlp_feats[spk].type_token_ratio:.3f}, "
            f"clause_density={nlp_feats[spk].clause_density:.2f}, "
            f"verb_rate={nlp_feats[spk].verb_rate:.3f}"
        )

    # ── 5. Video features ───────────────────────────────────────────────
    face_agg: dict[int, FaceAggregatedFeatures] = {}
    if not skip_video:
        from .video_features import aggregate_face_features, extract_video_features

        raw_faces = extract_video_features(
            video_path,
            sample_fps=video_sample_fps,
            run_emotion=run_emotion,
        )
        if raw_faces:
            face_agg = aggregate_face_features(raw_faces, transcript.audio_duration)
            for fid, agg in face_agg.items():
                print(
                    f"[pipeline] face_{fid}: dominant={agg.dominant_emotion}, "
                    f"looking_away={agg.looking_away_ratio:.1%}, "
                    f"blink_rate={agg.blink_rate_per_min:.1f}/min"
                )

    # ── 6. Assemble full result ─────────────────────────────────────────
    result = {
        "session_info": {
            "video_path": str(video_path),
            "video_name": video_path.name,
            "audio_duration_sec": transcript.audio_duration,
            "language": transcript.language,
            "speakers": transcript.speakers,
            "extraction_time_sec": round(time.time() - t0, 1),
        },
        "speakers": {},
        "video_features": {},
    }

    for spk in transcript.speakers:
        result["speakers"][spk] = {
            "speech": _clean_dict(asdict(speech_feats[spk])),
            "nlp": _clean_dict(asdict(nlp_feats[spk])),
        }

    for fid, agg in face_agg.items():
        result["video_features"][f"face_{fid}"] = _clean_dict(asdict(agg))

    # ── 7. Write outputs ────────────────────────────────────────────────
    json_path = output_dir / f"{stem}_features.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[pipeline] Full features → {json_path}")

    csv_path = output_dir / f"{stem}_features_flat.csv"
    _write_flat_csv(result, csv_path)
    print(f"[pipeline] Flat CSV     → {csv_path}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"{'=' * 70}\n")

    return result


def _clean_dict(d: dict) -> dict:
    """Remove internal fields and convert numpy types for JSON."""
    cleaned = {}
    for k, v in d.items():
        if k == "response_latencies":
            continue
        if hasattr(v, "item"):
            v = v.item()
        cleaned[k] = v
    return cleaned


def _write_flat_csv(result: dict, csv_path: Path) -> None:
    """Flatten the nested result dict into a single CSV row (one per session)."""
    row: dict[str, object] = {
        "video_name": result["session_info"]["video_name"],
        "audio_duration_sec": result["session_info"]["audio_duration_sec"],
        "language": result["session_info"]["language"],
    }

    for spk, data in result["speakers"].items():
        prefix = spk.lower()
        for domain_name, domain_data in data.items():
            for feat_name, feat_val in domain_data.items():
                if isinstance(feat_val, dict):
                    for sub_k, sub_v in feat_val.items():
                        row[f"{prefix}_{domain_name}_{feat_name}_{sub_k}"] = sub_v
                else:
                    row[f"{prefix}_{domain_name}_{feat_name}"] = feat_val

    for face_key, face_data in result.get("video_features", {}).items():
        for feat_name, feat_val in face_data.items():
            if isinstance(feat_val, dict):
                for sub_k, sub_v in feat_val.items():
                    row[f"{face_key}_{feat_name}_{sub_k}"] = sub_v
            else:
                row[f"{face_key}_{feat_name}"] = feat_val

    df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)
