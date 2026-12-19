#!/usr/bin/env python3
"""Run OpenVoice V2 ToneColorConverter over the spike manifest."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--repo", default=str(REPO_ROOT / "spike/vendor/OpenVoice"))
    ap.add_argument("--model-dir", default=str(REPO_ROOT / "spike/artifacts/vc/models/OpenVoiceV2"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tau", nargs="+", type=float, default=[0.3, 0.7])
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    from openvoice.api import ToneColorConverter

    manifest = json.loads(Path(args.manifest).read_text())
    samples = Path(args.samples_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    converter_dir = Path(args.model_dir) / "converter"
    config = converter_dir / "config.json"
    checkpoint = converter_dir / "checkpoint.pth"

    t0 = time.time()
    converter = ToneColorConverter(str(config), device=args.device)
    converter.load_ckpt(str(checkpoint))
    load_s = time.time() - t0

    for pair in manifest["pairs"]:
        if args.ids and pair["id"] not in args.ids:
            continue
        source = samples / pair["source"]
        target = samples / pair["target"]
        if not source.exists() or not target.exists():
            print(f"skip {pair['id']}: missing sample", file=sys.stderr)
            continue
        t0 = time.time()
        source_se = converter.extract_se([str(source)])
        target_se = converter.extract_se([str(target)])
        se_s = time.time() - t0
        for tau in args.tau:
            out = out_dir / f"openvoice_{pair['id']}_tau{tau}.wav"
            t0 = time.time()
            converter.convert(
                str(source), source_se, target_se, str(out), tau=tau
            )
            elapsed = time.time() - t0
            audio, sr = sf.read(out)
            src_audio, src_sr = sf.read(source)
            meta = {
                "model": "openvoice",
                "variant": f"tau{tau}",
                "pair": pair["id"],
                "group": pair.get("group", ""),
                "device": args.device,
                "load_s": round(load_s, 2),
                "se_s": round(se_s, 2),
                "time_s": round(elapsed, 2),
                "source_s": round(len(src_audio) / src_sr, 3),
                "output_s": round(len(audio) / sr, 3),
                "output_sr": sr,
                "rtf": round(elapsed / (len(audio) / sr), 3),
                "peak": round(float(np.abs(audio).max()), 3),
                "maxrss_mb": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                ),
                "output": str(out),
            }
            out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
            print(json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
