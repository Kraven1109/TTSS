# ComfyUI-TTSS Nodes Reference

## 1. `TTSSTextToSpeech` (`🗣️ TTSS Text-to-Speech`)
Unified dynamic TTS node. Switching `engine` automatically updates `model`, `language`, and `voice` options.

- **Required inputs:**
  - `text` (`STRING`, multiline)
  - `engine` (`edge-tts`, `vieneu`, `kokoro`, `cosyvoice`)
  - `model` (dynamic per engine; hidden for `edge-tts` & `kokoro`)
  - `language` (dynamic per engine; filters 315+ Edge-TTS voices by locale, hidden for `vieneu`)
  - `voice` (dynamic per engine & language filter)
  - `speed` (`FLOAT`, `0.5 – 2.0`, default `1.0`)
- **Optional inputs:** `text_input` (`STRING`), `srt_input` (`SRTPATH`), `context_audio` (`AUDIO` — enables zero-shot cloning when using `vieneu` or `cosyvoice`).
- **Outputs:** `audio` (`AUDIO`), `audio_path` (`AUDIOPATH`).

## 2. `TTSSVoiceClone` (`🎙️ TTSS Voice Clone`)
Dedicated zero-shot voice cloning from a short reference clip (3–10s).

- **Required inputs:**
  - `engine` (`vieneu`, `cosyvoice`)
  - `model` (dynamic: VieNeu v3 Turbo GPU/ONNX / v3 Nano, or local CosyVoice 2/3)
  - `language` (`Vietnamese` for VieNeu; `Auto`/EN/ZH/JA/KO/YUE for CosyVoice)
  - `text` (`STRING`, multiline)
  - `reference_audio` (`AUDIO`)
  - `speed` (`FLOAT`)
- **Optional inputs:** `prompt_text`, `instruct_text` (shown only for `cosyvoice`; hidden for `vieneu`).
- **Outputs:** `audio` (`AUDIO`), `audio_path` (`AUDIOPATH`).

## 3. `TTSSSpeechConversion` (`🧬 TTSS Speech Conversion (STS)`)
Transfers the speaker timbre from `reference_audio` onto `source_audio` while preserving source pacing and performance.

- **Engine Selection Guide:**
  - **`cosyvoice_vc`** (`Fun-CosyVoice3-0.5B`) — **Recommended for Vietnamese** (Bắc/Trung/Nam) and tonal languages; preserves tones cleanly. Pair with a same-gender source voice.
  - **`seed_vc`** (`seed_vc_v2 (SoTA Timbre)` / `seed_vc_v2_style`) — **Recommended for English** zero-shot timbre & style/accent conversion.
- **Required inputs:** `sts_engine` (`seed_vc`, `cosyvoice_vc`), `source_audio` (`AUDIO`), `reference_audio` (`AUDIO`).
- **Optional inputs:** `preset` (Seed-VC v2/v1 presets or local CosyVoice models), `diffusion_steps` (`INT`, shown only for `seed_vc`), `speed` (`FLOAT`).
- **Outputs:** `converted_audio` (`AUDIO`), `converted_audio_path` (`AUDIOPATH`).

## 4. Audio I/O & Studio DSP Nodes
- **`TTSSLoadAudio`**: Loads `input/` audio or `custom_path` with optional slicing (`start_time_s`/`end_time_s`) and `-1.0 dBFS` speech enhancement.
- **`TTSSLoadSRT`**: Loads `.srt` subtitle files for TTS.
- **`TTSSEnhanceAudio`**: Studio bandpass (`50 Hz – 16 kHz`), optional spectral denoise, soft noise gate, and `-1.0 dBFS` peak normalization.
- **`TTSSCombineAudio`**: Concatenates up to 4 `AUDIO` inputs with `gap_ms`.
- **`TTSSPreviewAudio`**: Inline HTML5 audio playback on the ComfyUI canvas.
- **`TTSSSaveAudio`**: Saves WAV / MP3 / FLAC / OGG inside ComfyUI `output/` with path-traversal containment, safe relative subfolder support (e.g. `episode_01/scene_02`), and optional timestamp suffix.
