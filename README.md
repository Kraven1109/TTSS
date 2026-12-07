# 🔊 ComfyUI-TTSS: Dynamic Multi-Engine TTS, Zero-Shot Voice Cloning & Studio STS Suite

A streamlined, ComfyUI-venv-safe Text-to-Speech, Zero-Shot Voice Cloning, and Speech-to-Speech (STS) audio mastering suite for **ComfyUI** — with live `/ttss/catalog` discovery and adaptive frontend dropdowns.

---

## ✨ Active Engine Roster (Verified Python 3.13 / PyTorch 2.x / Transformers 5.x Safe)

### 🗣️ Text-to-Speech (4 Engines)
| Engine | Role | Highlights | Local Models |
|---|---|---|---|
| **`vieneu`** | **#1 Local Vietnamese TTS & Voice Clone (Offline 48 kHz)** | **VieNeu-TTS v3 Turbo (48 kHz GPU/CPU-ONNX)** & **v3 Nano (24 kHz CPU)**, 25 dynamic Bắc/Trung/Nam presets (incl. **8 Southern VN voices**: `Adam`, `Thái Sơn`, `Minh Triết`, `Đức Trí`, `⭐ Thùy Dung`, `Thục Đoan`, `Mỹ Duyên`, `Kim Thanh`), 3–8s native zero-shot voice cloning, `[cười]`/`[thở dài]`/`[hắng giọng]` tags. | Auto-cached via HuggingFace / `models/TTS/vieneu/` |
| **`edge-tts`** | **Cloud Multilingual (Zero GPU)** | `edge-tts >= 7.4.2`, 315+ neural voices with dynamic language filtering (`Vietnamese (vi-VN)`, `English`, etc.), built-in retry, ideal clean source for STS. | Stateless (cloud) |
| **`kokoro`** | **Ultra-Fast English (Offline CPU)** | 82M ONNX neural model (Apache-2.0), ~0.2–1.5s synthesis on CPU, 28 voices across 9 language codes. | `models/TTS/kokoro/` |
| **`cosyvoice`** | **Multilingual Zero-Shot / Instruct** | Vendored FunAudioLLM CosyVoice 2 & 3 (`Fun-CosyVoice3-0.5B`, `CosyVoice2-0.5B`) for EN/ZH/JA/KO/YUE cloning & style control. | `models/TTS/CosyVoice/` *(auto-discovered)* |

### 🧬 Speech-to-Speech / Timbre Conversion (2 Engines)
| Engine | Best For | Highlights | Local Models |
|---|---|---|---|
| **`cosyvoice_vc`** | **#1 Zero-Shot STS for Vietnamese & Tonal Languages** | Vendored `Fun-CosyVoice3-0.5B` / `CosyVoice2-0.5B` VC (24 kHz). Verified in A/B listening tests to preserve all 6 Vietnamese tones & Southern accents cleanly with zero foreign accent. Always pair with a **same-gender** source voice. | `models/TTS/CosyVoice/` |
| **`seed_vc`** | **Top 1–2 Zero-Shot STS for English (Timbre + Style/Accent)** | Vendored **Seed-VC v2** (`seed_vc_v2 (SoTA Timbre)`, `seed_vc_v2_style`, plus classic `seed_vc_v1_whisper`) with `-0.5 dBFS` anti-clipping headroom. Top-tier for English zero-shot timbre/accent conversion; **not recommended for Vietnamese tonal speech** (use `cosyvoice_vc` for VN STS or `vieneu` for VN cloning). | `models/TTS/Seed-VC/v2/` |

---

## 🎛️ Dynamic Catalog & Adaptive UI (`/ttss/catalog`)

- Switching **`engine`** (or **`sts_engine`**) dynamically updates:
  - Available **`model` / `preset`** options (including locally discovered checkpoints on disk).
  - Available **`language`** filters (e.g. selecting `Vietnamese (vi-VN)` on `edge-tts` instantly filters 315+ voices down to Vietnamese voices).
  - Available **`voice`** presets (e.g. 25 live VieNeu v3 Turbo voices loaded directly from SDK metadata + `zero_shot`).
  - Widget visibility (irrelevant options like `diffusion_steps`, `prompt_text`, `instruct_text`, or `model` hide automatically via ComfyUI v1.x `widget.hidden`).
  - Live **Engine Status Badge** (`🟢 Ready`, `🟡 Auto-Download`, `🔴 Missing Dependencies`) with diagnostic tooltip.

---

## 🧩 Node Catalog (9 Unified Nodes)

| Category | Node Class | Display Name | Purpose |
|---|---|---|---|
| 🗣️ **TTS** | `TTSSTextToSpeech` | `🗣️ TTSS Text-to-Speech` | Unified 6-widget dynamic TTS (`edge-tts`, `vieneu`, `kokoro`, `cosyvoice`). |
| 🎙️ **Cloning** | `TTSSVoiceClone` | `🎙️ TTSS Voice Clone` | Dedicated Zero-Shot Voice Cloning (`vieneu`, `cosyvoice`). |
| 🧬 **STS** | `TTSSSpeechConversion` | `🧬 TTSS Speech Conversion (STS)` | Speech-to-Speech Timbre Transfer (`seed_vc`, `cosyvoice_vc`). |
| 📥 **I/O** | `TTSSLoadAudio` | `📥 TTSS Load Audio` | Load audio (`input/` or `custom_path`) with trimming and speech enhancement. |
| 📄 **I/O** | `TTSSLoadSRT` | `📄 TTSS Load SRT Subtitle` | Parse `.srt` subtitles for synthesis. |
| 🎚️ **DSP** | `TTSSEnhanceAudio` | `🎚️ TTSS Enhance Audio (-1.0 dBFS Normalizer)` | Peak normalization (`-1.0 dBFS`), bandpass filter (`50 Hz – 16 kHz`), optional spectral denoise. |
| 🔀 **DSP** | `TTSSCombineAudio` | `🔀 TTSS Combine Audio` | Concatenate up to 4 audio streams with configurable silence gap. |
| 🎧 **Utility** | `TTSSPreviewAudio` | `🎧 TTSS Preview Audio` | Inline HTML5 audio player widget on canvas. |
| 💾 **Utility** | `TTSSSaveAudio` | `💾 TTSS Save Audio` | Export WAV/MP3/FLAC/OGG to `output/`. |

---

## 📁 Unified Model Directory Layout

```text
ComfyUI/models/
├── TTS/
│   ├── CosyVoice/              # Fun-CosyVoice3-0.5B, CosyVoice2-0.5B
│   ├── kokoro/                 # kokoro-v1.0.onnx, voices-v1.0.bin
│   ├── Seed-VC/                # Seed-VC DiT & BigVGAN checkpoints
│   ├── vieneu/                 # VieNeu local cache / optional LoRA adapters
│   └── edge_voices_cache.json  # Cached Microsoft Edge neural voice list
└── cosyVoice -> TTS/CosyVoice  # Unified symlink (zero duplication with FL-CosyVoice3)
```

---

## 🚫 Deprecated Engines (Removed for Venv Stability & Quality)

| Removed Engine | Reason |
|---|---|
| `qwen3-tts` (`TTSSQwen3VoiceDesign`) | `qwen-tts==0.1.1` forces `transformers 5.x → 4.57.3` & `huggingface-hub 1.x → 0.36.2` downgrades, loops garbage EOS under `transformers 5.x`, and produced Chinese-accented Vietnamese. |
| `chatterbox_tts` / `chatterbox_sts` | `chatterbox-tts` forces downgrades of 10 core ComfyUI packages (`torch`, `torchaudio`, `transformers`, `diffusers`, `triton`, etc.) and failed Vietnamese tone benchmarks. |
| `fish_speech_s2` | `fish-speech` forces downgrades of 13 core ComfyUI packages (`numpy`, `pydantic`, `protobuf`, `datasets`, `pandas`, etc.). |
| `csm` (Sesame CSM-1B) | Obsolete 7.8 GB English-only model superseded by `kokoro` and `cosyvoice`. |
| `orpheus` (3B) | Legacy Windows `llama.cpp` GGUF path coupling, no Vietnamese support. |
| `indextts_2` | Unimplemented registry placeholder. |

---

## 🧪 Verification Commands

```bash
# 1. Verify packages and dynamic catalog readiness (CPU-only)
COMFYUI_MODELS_DIR=/DATA2/ComfyUI_portable/ComfyUI/models python tests/check_packages.py

# 2. Run CPU-safe TTS tests (Edge-TTS + Kokoro + catalog checks)
COMFYUI_MODELS_DIR=/DATA2/ComfyUI_portable/ComfyUI/models python tests/test_tts_engines.py

# 3. Run GPU/ONNX voice cloning & STS tests (when GPU is idle)
COMFYUI_MODELS_DIR=/DATA2/ComfyUI_portable/ComfyUI/models python tests/test_voice_cloning.py
COMFYUI_MODELS_DIR=/DATA2/ComfyUI_portable/ComfyUI/models python tests/test_sts_engines.py
```
