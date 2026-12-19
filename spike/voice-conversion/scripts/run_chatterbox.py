#!/usr/bin/env python3
"""Run Chatterbox VC over the spike manifest."""
import argparse
import json
import resource
import time
from pathlib import Path

import soundfile as sf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()

    from chatterbox.vc import ChatterboxVC

    manifest = json.loads(Path(args.manifest).read_text())
    samples = Path(args.samples_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.local_dir:
        model = ChatterboxVC.from_local(args.local_dir, args.device)
    else:
        model = ChatterboxVC.from_pretrained(args.device)
    load_s = time.time() - t0
    prefix = f"chatterbox_{args.tag}_" if args.tag else "chatterbox_"

    for pair in manifest["pairs"]:
        if args.ids and pair["id"] not in args.ids:
            continue
        source = samples / pair["source"]
        target = samples / pair["target"]
        if not source.exists() or not target.exists():
            print(f"skip {pair['id']}: missing sample", flush=True)
            continue
        for run in range(1, args.runs + 1):
            out = out_dir / f"{prefix}{pair['id']}_run{run}.wav"
            t0 = time.time()
            wav = model.generate(
                audio=str(source), target_voice_path=str(target)
            )
            elapsed = time.time() - t0
            audio = wav.squeeze().detach().cpu().numpy().astype("float32")
            sf.write(out, audio, model.sr)
            src_audio, src_sr = sf.read(source)
            meta = {
                "model": "chatterbox",
                "variant": args.tag or f"run{run}",
                "run": run,
                "pair": pair["id"],
                "group": pair.get("group", ""),
                "device": args.device,
                "load_s": round(load_s, 2),
                "time_s": round(elapsed, 2),
                "source_s": round(len(src_audio) / src_sr, 3),
                "output_s": round(len(audio) / model.sr, 3),
                "output_sr": model.sr,
                "rtf": round(elapsed / (len(audio) / model.sr), 3),
                "peak": round(float(abs(audio).max()), 3),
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
