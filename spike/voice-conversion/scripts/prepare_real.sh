#!/bin/bash
# Downloads public Wikimedia Commons speech for real-voice checks.
# Audio stays in the ignored artifacts directory; see README for attribution.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$(dirname "$HERE")/../artifacts/vc/samples}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fsSL -o "$TMP/ayar.mp3" "https://upload.wikimedia.org/wikipedia/commons/d/dd/Leyenda_de_los_hermanos_ayar.mp3"
curl -fsSL -o "$TMP/halflife2.ogg" "https://upload.wikimedia.org/wikipedia/commons/a/a0/Es-Half-Life_2-article.ogg"
curl -fsSL -o "$TMP/demo_source.mp3" "https://raw.githubusercontent.com/myshell-ai/OpenVoice/main/resources/demo_speaker2.mp3"
curl -fsSL -o "$TMP/demo_target.mp3" "https://raw.githubusercontent.com/myshell-ai/OpenVoice/main/resources/example_reference.mp3"

trim() { # input start duration output
  ffmpeg -hide_banner -loglevel error -y -ss "$2" -t "$3" -i "$1" -ac 1 -ar 24000 -c:a pcm_s16le "$OUT/$4"
}
trim "$TMP/ayar.mp3" 29.2 9.0 real_source_es2.wav
trim "$TMP/halflife2.ogg" 13.4 8.2 real_target_es.wav
trim "$TMP/demo_source.mp3" 0 10.0 real_source.wav
trim "$TMP/demo_target.mp3" 0 7.0 real_target.wav
for f in "$OUT"/real_*.wav; do
  printf '%s %.2fs\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$f")"
done
