# Spike — Voice conversion para cambiar la voz de un audio

Estado: **completado; decisión 2026-12-18: no se implementa por ahora.**
Fecha: 2026-12-18. Entorno: Apple M4, 16 GB RAM, macOS 26.7, Python 3.11, PyTorch MPS/CPU.

## Pregunta

¿Se puede cambiar la voz de un audio existente manteniendo tiempos e intención
exactos con **OmniVoice**, o hace falta otro modelo?

**Respuesta corta:** hace falta otro modelo. OmniVoice es un TTS zero-shot
(`texto → voz`); su audio de referencia elige el timbre, pero no convierte un
audio existente. Se probaron dos candidatos offline con licencia compatible con
la app (Apache-2.0) en Apple Silicon.

## Candidatos

| Modelo | Licencia | Tamaño | Resultado del spike |
|---|---|---|---|
| **OpenVoice V2** `ToneColorConverter` | MIT (código y pesos) | 125 MB + entorno 744 MB | Rápido y exacto en tiempos, pero **degrada contenido en voz real** y apenas mueve la identidad vocal. Descartado. |
| **Chatterbox VC** (`ResembleAI/chatterbox` S3Gen) | Wrapper Apache-2.0; pesos Chatterbox MIT | 1.06 GB + entorno 1.1 GB | Mejor identidad vocal y buena inteligibilidad en voz real, pero **falla contenido en varias voces TTS sintéticas**. Único candidato a prototipo, con condiciones. |
| Seed-VC | GPL-3.0 | 142–821 MB | Excluido: incompatible con la app Apache-2.0. |
| MeanVC / MeanVC2 | Apache-2.0 | 147–350 MB + vocoder | No probado: encoder de contenido FastU2++ orientado a zh/en y checkpoint WavLM manual por Google Drive. |
| RVC | MIT (código); modelos por voz | — | No es zero-shot: requiere entrenar por voz; no encaja con clonar desde 3–10 s. |
| Humaneness Voice Converter | Apache-2.0 (código) / CC-BY-4.0 (pesos) | 1.06 GB + Ears 388 MB | No probado: basado en Chatterbox, entrenado en inglés/alemán, sin garantía multilingüe; candidato solo si se necesita emoción. |

## Protocolo

- **Sintético español (macOS `say`):** 6 pares con voces Paulina, Reed y Mónica
  (mujer/hombre, es-MX/es-ES), fuente de 9,4–10 s con pausas y énfasis, referencia
  de 5,5–6,8 s. Tres pares extra con Flo/Eddy para probar robustez.
- **Voz real española:** narración de *Leyenda de los hermanos Ayar* (Wikimedia
  Commons, CC BY 2.5) → narrador de *Half-Life 2* en español (Wikimedia Commons,
  CC BY-SA 3.0). Clip de 9 s → referencia de 8,2 s.
- **Voz real inglesa:** muestras de `myshell-ai/OpenVoice` (repo MIT), 10 s → 7 s.
- **Métricas proxy:** similitud ASR (Whisper small MLX; control puntual con
  Qwen3-ASR), coseno de hablante ECAPA (SpeechBrain), deriva de duración,
  correlación de contorno F0 y de envolvente de energía, lag en tramas de 10 ms,
  RTF y RSS máximo. **No sustituyen la escucha humana.**

## Resultados (voz sintética española, 6 pares principales)

| Métrica | OpenVoice V2 τ=0.3 | Chatterbox VC (run 1 / run 2) |
|---|---|---|
| Similitud ASR media (min–max) | **1.00** (0.996–1.0) | 0.94 (0.79–1.0) / 0.93 (0.76–1.0) |
| Similitud hablante destino (media) | 0.39 | **0.63 / 0.62** |
| Similitud hablante fuente (media) | 0.41 | 0.27 / 0.28 |
| Correlación contorno F0 | 0.94 | 0.92 / 0.90 |
| Correlación envolvente energía | **0.97** | 0.86 |
| Desfase máximo de envolvente | **0 ms** | 20 ms |
| Deriva de duración media (min–max) | **−5.7 ms** (−8.5…−0.3) | −18.0 ms (−29.7…−6.4) |
| RTF (CPU / MPS) | **0.18–0.20** (CPU) | 0.35–0.56 (MPS, caliente/frío) |
| RSS máximo | 1.7–2.2 GB | 2.7–2.9 GB |

OpenVoice rezagó en identidad vocal: en varios pares la similitud con la fuente
(0.57–0.63) fue mayor que con el destino (0.40–0.53). Chatterbox movió la voz
claramente hacia el destino (0.51–0.82) conservando tiempos y prosodia.

## Resultados (voz real)

| Par | Modelo | ASR | Hablante destino / fuente | F0 corr | Env corr | Lag | Δ duración |
|---|---|---|---|---|---|---|---|
| Español real | Chatterbox run 1 / 2 | **0.93 / 0.96** | 0.57–0.60 / 0.18–0.20 | 0.97 | 0.86–0.88 | 0 ms | **0 ms** |
| Español real | OpenVoice τ=0.3 / 0.7 | 0.68 / **0.30** | 0.44 / 0.12 | 0.95–0.96 | 0.91 | 0 ms | −2.3 ms |
| Inglés real | Chatterbox run 1 / 2 | **1.00 / 0.95** | 0.53–0.54 / 0.21 | 0.68–0.79 | 0.89–0.90 | 0 ms | **0 ms** |
| Inglés real | OpenVoice τ=0.3 / 0.7 | 0.82 / 0.90 | 0.34–0.27 / 0.28–0.29 | 0.76–0.89 | 0.97–0.98 | 0 ms | −3.8 ms |

OpenVoice τ=0.7 degradó gravemente voz real española (salida no inteligible).
Chatterbox fue el único que mantuvo contenido inteligible en voz real, con
identidad vocal claramente desplazada y duración exacta. En los pares sintéticos
con voz de hombre (Reed) hacia mujer, Chatterbox falló contenido de forma
repetida (ASR 0.76–0.89); con voces sintéticas el resultado depende demasiado de
la voz de origen.

Las pruebas con Chatterbox v3 (`s3gen_v3`) no mejoraron el contenido en español
sintético (ASR 0.80 en Reed→Paulina) y fueron algo más lentas; no se recomienda
como sustituto directo.

## Lectura de producto

1. **Para audio grabado (voz real), Chatterbox VC es el único candidato viable**
   de los probados: cambia la voz, conserva duración exacta y prosodia, funciona
   offline en Apple Silicon por MPS y tiene licencia compatible.
2. **Para audio generado por OmniVoice, no conviene VC:** es más fiable regenerar
   con OmniVoice usando el texto/segmentos y la voz destino, aceptando que es una
   nueva interpretación (no conserva microtiempos ni intención exacta). VC puede
   quedar como opción avanzada solo tras validar más voces.
3. **Bloqueos antes de integrar Chatterbox:**
   - requiere un **segundo motor PyTorch/MPS** (~1.1 GB de entorno, 1.06 GB de
     pesos, 2.7–2.9 GB RSS) o portar el pipeline a MLX reutilizando los
     componentes Chatterbox que ya existen en `mlx-audio` (S3Tokenizer, S3Gen,
     CAMPPlus);
   - faltan pruebas con **voces humanas españolas reales** (varios hablantes y
     emociones) y escucha humana; las métricas ASR son proxy;
   - el watermark PerTH y la dependencia `setuptools<81` deben resolverse en el
     empaquetado.
4. **OpenVoice V2 no se recomienda** para producción: es rápido y preciso en
   tiempos, pero su conversión degrada contenido en voz real y no demuestra una
   transferencia de identidad suficiente.

## Decisión

**No se integra voice conversion por ahora.** El desarrollo normal sigue con
OmniVoice; esta rama queda como evidencia para reevaluar más adelante.

## Recomendación del spike

- **No integrar OpenVoice V2.**
- **Prototipar Chatterbox VC para “Cambiar voz” sobre audio importado/grabado**,
  primero midiendo una versión MLX o un engine pack PyTorch separado; usar
  OmniVoice para clips sintéticos.
- Antes de decidir, hacer una prueba de escucha con los WAV de
  `spike/artifacts/vc/outputs/` y ampliar el set con grabaciones reales en español
  (con consentimiento).

## Reproducir

```bash
cd spike/voice-conversion

# Muestras sintéticas; las reales son opcionales (se descargan a artifacts ignorados)
./scripts/make_samples.sh
./scripts/prepare_real.sh

# Entornos (los pesos no se commitean)
uv venv ../../spike/vendor/openvoice --python 3.11
uv pip install --python ../../spike/vendor/openvoice/bin/python \
  "torch==2.5.1" "torchaudio==2.5.1" numpy soundfile librosa inflect unidecode \
  eng-to-ipa pypinyin jieba cn2an huggingface_hub wavmark
git clone --depth 1 https://github.com/myshell-ai/OpenVoice ../../spike/vendor/OpenVoice
hf download myshell-ai/OpenVoiceV2 --include "converter/*" \
  --local-dir ../../spike/artifacts/vc/models/OpenVoiceV2

uv venv ../../spike/vendor/chatterbox --python 3.11
uv pip install --python ../../spike/vendor/chatterbox/bin/python chatterbox-tts "setuptools<81"
# El primer uso descarga s3gen.safetensors + conds.pt (~1.5 GB) de ResembleAI/chatterbox.

uv venv ../../spike/vendor/eval --python 3.11
uv pip install --python ../../spike/vendor/eval/bin/python \
  "torch==2.5.1" "torchaudio==2.5.1" numpy scipy soundfile librosa speechbrain mlx-whisper

# Conversión y evaluación
../../spike/vendor/openvoice/bin/python scripts/run_openvoice.py \
  --manifest manifest.json --samples-dir ../../spike/artifacts/vc/samples \
  --output-dir ../../spike/artifacts/vc/outputs --device cpu --tau 0.3 0.7
../../spike/vendor/chatterbox/bin/python scripts/run_chatterbox.py \
  --manifest manifest.json --samples-dir ../../spike/artifacts/vc/samples \
  --output-dir ../../spike/artifacts/vc/outputs --device mps
../../spike/vendor/eval/bin/python scripts/evaluate.py \
  --manifest manifest.json --samples-dir ../../spike/artifacts/vc/samples \
  --outputs-dir ../../spike/artifacts/vc/outputs \
  --out-json ../../spike/artifacts/vc/eval.json --out-tsv ../../spike/artifacts/vc/eval.tsv
```

Notas de reproducibilidad:

- OpenVoice requiere `torch==2.5.1`: versiones más nuevas eliminan
  `torch.jit.script`, que el código de OpenVoice usa.
- OpenVoice en MPS falla en la convolución de upsampling (`Output channels >
  65536`); CPU es su ruta estable y ya corre a ~0.19× tiempo real.
- Chatterbox requiere `setuptools<81` en Python 3.11 para que `perth` importe
  `pkg_resources`.
- Los números exactos varían con la versión de macOS, las voces `say`, la
  longitud de las referencias y la aleatoriedad del flow matching.

## Créditos de audio real (solo en artifacts ignorados)

- *Leyenda de los hermanos ayar* — mberrocal, Wikimedia Commons, CC BY 2.5.
- *Es-Half-Life 2-article.ogg* — hablante Asancu, Wikimedia Commons, CC BY-SA 3.0.
- `demo_speaker2.mp3` / `example_reference.mp3` — repositorio `myshell-ai/OpenVoice` (MIT).
