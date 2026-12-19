#!/usr/bin/env python3
"""Objective metrics for the voice-conversion spike.

Proxy metrics only: ASR similarity, ECAPA speaker cosine, duration drift,
energy-envelope correlation/lag and F0 contour correlation. Always pair these
with human listening before making a product decision.
"""
import argparse
import difflib
import json
import re
from pathlib import Path

import librosa
import mlx_whisper
import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier

REPO_ROOT = Path(__file__).resolve().parents[3]

OUT_RE = [
    ("openvoice", re.compile(r"^openvoice_(.+)_tau([0-9.]+)\.wav$")),
    ("chatterbox", re.compile(r"^chatterbox_(.+)_run([0-9]+)\.wav$")),
    ("chatterbox_tag", re.compile(r"^chatterbox_(v[0-9]+)_(.+)\.wav$")),
]


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\wáéíóúüñ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def rms_envelope(audio: np.ndarray, sr: int) -> np.ndarray:
    y = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=16000)
    frames = librosa.util.frame(y, frame_length=400, hop_length=160)
    return np.sqrt((frames**2).mean(axis=0) + 1e-12)


def envelope_metrics(source_env: np.ndarray, output_env: np.ndarray, max_lag=20):
    n = min(len(source_env), len(output_env))
    x = source_env[:n]
    y = output_env[:n]
    x = (x - x.mean()) / (x.std() + 1e-9)
    y = (y - y.mean()) / (y.std() + 1e-9)
    best = (-2.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(x[lag:], y[: n - lag]) / (n - lag))
        else:
            c = float(np.dot(x[: n + lag], y[-lag:]) / (n + lag))
        if c > best[0]:
            best = (c, lag)
    return float(np.dot(x, y) / n), best[0], best[1]


def f0_contour(audio: np.ndarray, sr: int):
    y = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=16000)
    y = librosa.effects.trim(y, top_db=35)[0]
    f0, voiced, _ = librosa.pyin(
        y, fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160
    )
    return f0, voiced


def f0_correlation(fa, va, fb, vb) -> float:
    n = min(len(fa), len(fb))
    a, b = fa[:n], fb[:n]
    mask = va[:n] & vb[:n] & np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return 0.0
    return float(np.corrcoef(np.log2(a[mask]), np.log2(b[mask]))[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-tsv", default=None)
    ap.add_argument("--whisper-repo", default="mlx-community/whisper-small-mlx")
    ap.add_argument(
        "--encoder-savedir",
        default=str(REPO_ROOT / "spike/artifacts/vc/models/spkrec-ecapa"),
    )
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    pairs = {p["id"]: p for p in manifest["pairs"]}
    samples = Path(args.samples_dir)
    outputs = Path(args.outputs_dir)

    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=args.encoder_savedir,
        run_opts={"device": "cpu"},
    )

    embeddings = {}
    f0s = {}
    envelopes = {}
    transcripts = {}
    durations = {}

    def embedding(path: Path):
        if path not in embeddings:
            audio, _ = librosa.load(str(path), sr=16000)
            with torch.inference_mode():
                emb = (
                    encoder.encode_batch(torch.tensor(audio).float().unsqueeze(0))
                    .squeeze()
                    .detach()
                    .numpy()
                )
            embeddings[path] = emb / np.linalg.norm(emb)
        return embeddings[path]

    def analyze(path: Path):
        if path not in f0s:
            audio, sr = sf.read(path)
            f0s[path] = f0_contour(audio, sr)
            envelopes[path] = rms_envelope(audio, sr)
            durations[path] = len(audio) / sr
        f0, voiced = f0s[path]
        return f0, voiced, envelopes[path], durations[path]

    def transcribe(path: Path) -> str:
        if path not in transcripts:
            result = mlx_whisper.transcribe(
                str(path),
                path_or_hf_repo=args.whisper_repo,
                verbose=None,
            )
            transcripts[path] = result["text"].strip()
        return transcripts[path]

    rows = []
    for output in sorted(outputs.glob("*.wav")):
        name = output.name
        model = variant = pair_id = None
        for kind, pattern in OUT_RE:
            match = pattern.match(name)
            if not match:
                continue
            if kind == "openvoice":
                model, pair_id, variant = "openvoice", match.group(1), f"tau{match.group(2)}"
            elif kind == "chatterbox":
                model, pair_id, variant = "chatterbox", match.group(1), f"run{match.group(2)}"
            else:
                model, variant, pair_id = "chatterbox", match.group(1), match.group(2)
            break
        if not model or pair_id not in pairs:
            continue
        pair = pairs[pair_id]
        source = samples / pair["source"]
        target = samples / pair["target"]
        if not source.exists() or not target.exists():
            continue

        src_f0, src_voiced, src_env, _ = analyze(source)
        tgt_f0, tgt_voiced, _, _ = analyze(target)
        out_f0, out_voiced, out_env, out_dur = analyze(output)
        src_dur = durations[source]
        duration_delta_ms = (out_dur - src_dur) * 1000
        zero_corr, best_corr, lag = envelope_metrics(src_env, out_env)
        src_emb = embedding(source)
        tgt_emb = embedding(target)
        out_emb = embedding(output)
        expected = pair.get("expected_text") or transcribe(source)
        text = transcribe(output)
        asr = float(
            difflib.SequenceMatcher(
                None, normalize(expected), normalize(text)
            ).ratio()
        )
        voiced_src = src_f0[src_voiced & np.isfinite(src_f0)]
        voiced_out = out_f0[out_voiced & np.isfinite(out_f0)]
        voiced_tgt = tgt_f0[tgt_voiced & np.isfinite(tgt_f0)]
        row = {
            "group": pair.get("group", ""),
            "pair": pair_id,
            "model": model,
            "variant": variant,
            "source_s": round(src_dur, 3),
            "output_s": round(out_dur, 3),
            "duration_delta_ms": round(duration_delta_ms, 1),
            "asr_similarity": round(asr, 3),
            "asr_text": text,
            "speaker_target_cos": round(float(np.dot(out_emb, tgt_emb)), 3),
            "speaker_source_cos": round(float(np.dot(out_emb, src_emb)), 3),
            "f0_source_hz": round(float(np.median(voiced_src)), 1) if len(voiced_src) else None,
            "f0_output_hz": round(float(np.median(voiced_out)), 1) if len(voiced_out) else None,
            "f0_target_hz": round(float(np.median(voiced_tgt)), 1) if len(voiced_tgt) else None,
            "f0_contour_corr": round(f0_correlation(src_f0, src_voiced, out_f0, out_voiced), 3),
            "envelope_corr_zero_lag": round(zero_corr, 3),
            "envelope_corr_best": round(best_corr, 3),
            "envelope_lag_frames_10ms": lag,
            "output": str(output),
        }
        rows.append(row)

    Path(args.out_json).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    if args.out_tsv:
        cols = [
            "group", "model", "variant", "pair", "source_s", "output_s",
            "duration_delta_ms", "asr_similarity", "speaker_target_cos",
            "speaker_source_cos", "f0_source_hz", "f0_output_hz", "f0_target_hz",
            "f0_contour_corr", "envelope_corr_zero_lag", "envelope_lag_frames_10ms",
        ]
        with Path(args.out_tsv).open("w") as fh:
            fh.write("\t".join(cols) + "\n")
            for row in rows:
                fh.write("\t".join(str(row[c]) for c in cols) + "\n")

    header = (
        f"{'group':9} {'model':10} {'variant':7} {'pair':15} "
        f"{'asr':>5} {'spkT':>5} {'spkS':>5} {'f0cor':>5} {'env':>5} "
        f"{'lag':>3} {'dms':>5}"
    )
    print(header)
    for r in rows:
        print(
            f"{r['group']:9} {r['model']:10} {r['variant']:7} {r['pair']:15} "
            f"{r['asr_similarity']:5.2f} {r['speaker_target_cos']:5.2f} "
            f"{r['speaker_source_cos']:5.2f} {r['f0_contour_corr']:5.2f} "
            f"{r['envelope_corr_zero_lag']:5.2f} {r['envelope_lag_frames_10ms']:3d} "
            f"{r['duration_delta_ms']:5.1f}"
        )

    print("\nAggregates (mean over outputs):")
    buckets = {}
    for r in rows:
        key = (r["group"], r["model"], r["variant"])
        buckets.setdefault(key, []).append(r)
    for (group, model, variant), items in sorted(buckets.items()):
        def avg(field):
            vals = [x[field] for x in items if x[field] is not None]
            return sum(vals) / len(vals) if vals else 0.0
        print(
            f"{group:9} {model:10} {variant:7} n={len(items):2d} "
            f"asr={avg('asr_similarity'):.2f} spkT={avg('speaker_target_cos'):.2f} "
            f"spkS={avg('speaker_source_cos'):.2f} f0cor={avg('f0_contour_corr'):.2f} "
            f"env={avg('envelope_corr_zero_lag'):.2f} "
            f"|lag|={abs(avg('envelope_lag_frames_10ms')):.1f} "
            f"dms={avg('duration_delta_ms'):.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
