#!/bin/bash
# Synthetic Spanish samples using macOS `say` voices.
# Usage: ./scripts/make_samples.sh [out_dir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$(dirname "$HERE")/../artifacts/vc/samples}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

SOURCE_TEXT="Buenos días. [[slnc 350]] Hoy quiero contarles una idea muy sencilla... [[slnc 250]] pero no quiero que suene apurada. [[slnc 450]] Cada pausa importa; cada intención también."
REF_TEXT="La luna se refleja en el agua tranquila mientras la ciudad duerme. Mañana será otro día para contar historias."

say_to_wav() {
  local voice="$1" rate="$2" text="$3" name="$4"
  say -v "$voice" -r "$rate" -o "$TMP/$name.aiff" "$text"
  ffmpeg -hide_banner -loglevel error -y -i "$TMP/$name.aiff" -ac 1 -ar 24000 -c:a pcm_s16le "$OUT/$name.wav"
}

say_to_wav "Paulina" 165 "$SOURCE_TEXT" "source_paulina"
say_to_wav "Reed (Spanish (Mexico))" 175 "$SOURCE_TEXT" "source_reed"
say_to_wav "Mónica" 165 "$SOURCE_TEXT" "source_monica"
say_to_wav "Flo (Spanish (Mexico))" 170 "$SOURCE_TEXT" "source_flo"
for spec in "Paulina:165:ref_paulina" "Reed (Spanish (Mexico)):170:ref_reed" "Mónica:165:ref_monica" "Flo (Spanish (Mexico)):170:ref_flo" "Eddy (Spanish (Mexico)):170:ref_eddy"; do
  IFS=':' read -r voice rate name <<< "$spec"
  say_to_wav "$voice" "$rate" "$REF_TEXT" "$name"
done
for f in "$OUT"/source_*.wav "$OUT"/ref_*.wav; do
  printf '%s %.2fs\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$f")"
done
