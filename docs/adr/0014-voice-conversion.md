# ADR-014 — Cambio de voz de un audio (voice conversion)

- **Estado:** rechazado por ahora (2026-12-18); no se implementa. Queda como evidencia para reevaluar.
- **Fecha:** 2026-12-18
- **Decisores:** Rafael Olivares

## Contexto

Lukuma Voice Creator usa **OmniVoice + MLX** para TTS zero-shot (`texto → voz`).
El usuario quiere cambiar la voz de un audio existente manteniendo tiempos e
intención. OmniVoice no hace `audio → audio`; su audio de referencia solo aporta
timbre. Para conservar tiempos y prosodia hace falta un modelo de **voice
conversion** adicional.

El spike `spike/voice-conversion/` probó candidatos offline en Apple Silicon con
licencia compatible con la app Apache-2.0, usando voz sintética española, voz
real española y voz real inglesa.

## Resultados

- **OpenVoice V2 (MIT):** RTF ~0.19 en CPU, duración casi exacta (lag 0, deriva
  ≤ 8 ms) y prosodia muy correlacionada, pero **degrada el contenido en voz real**
  (ASR 0.68–0.90; τ=0.7 puede volverlo ininteligible) y la identidad vocal apenas
  se desplaza (coseno destino 0.28–0.53, a menudo menor que con la fuente).
  Descartado para producto.
- **Chatterbox VC (wrapper Apache-2.0, pesos MIT):** en voz real obtuvo ASR
  0.93–1.00, duración exacta (0 ms de deriva) y buena transferencia de identidad
  (coseno destino 0.53–0.60, fuente 0.18–0.21), con RTF ~0.4–0.65 en MPS y
  2.7–2.9 GB RSS. En voz sintética española falló contenido en varias voces
  (ASR 0.76–0.89 en 2–3 de 6 pares), sobre todo fuente masculina hacia destino
  femenino. Es el único candidato viable, condicionado a más QA.
- **Seed-VC** queda excluido por GPL-3.0. **MeanVC/MeanVC2**, **RVC** y
  **Humaneness Voice Converter** no se probaron por idioma/dependencias,
  necesidad de entrenamiento por voz o foco inglés/alemán.

## Decisión propuesta

1. **No integrar OpenVoice V2.**
2. **Usar OmniVoice para clips generados:** “cambiar voz” en audio sintético se
   resuelve mejor regenerando con texto/segmentos y voz destino (nueva
   interpretación, no VC).
3. **Prototipar Chatterbox VC solo para audio importado/grabado**, detrás de un
   segundo engine pack o, preferiblemente, de un port MLX que reutilice los
   componentes Chatterbox de `mlx-audio` (S3Tokenizer, S3Gen, CAMPPlus).
4. Antes de convertirlo en feature, completar escucha humana con WAV del spike y
   una matriz de voces humanas españolas (varias voces, emociones y acentos),
   con consentimiento y aviso de watermark/licencia.

## Consecuencias

- Agregar Chatterbox VC suma ~1.06 GB de pesos y, si es PyTorch MPS, ~1.1 GB
  de entorno y ~2.7 GB RSS; un port MLX reduciría el coste y mantendría el
  empaquetado actual.
- La UI debe separar **“Cambiar voz (conservar interpretación)”** (VC, audio
  grabado) de **“Regenerar con otra voz”** (OmniVoice, audio sintético).
- No se puede prometer “intención exacta” con VC: conserva duración, energía y
  contorno F0, pero la calidad depende de la voz y del modelo.
- Cualquier modelo nuevo requiere revisar licencia de pesos, consentimiento y
  watermark antes de distribuirlo.

## Decisión final (2026-12-18)

Tras revisar los resultados del spike, se decide **no agregar voice conversion por ahora**.
Lukuma Voice Creator sigue con OmniVoice para síntesis; para cambiar la voz de un clip
generado se usará el flujo normal de regeneración con la voz destino. El spike y los
artefactos quedan como referencia en la rama `spike/voice-conversion` para una posible
reevaluación futura con más datos de voz real y un port MLX.
