# ComfyUI-TTSS Architecture

## High-Level Design

ComfyUI-TTSS uses a **Dynamic Catalog + Thin Adapter** architecture so ComfyUI nodes, backend inference engines, and the frontend JS canvas stay automatically synchronized:

```text
PromptServer (/ttss/catalog)
        │
        ▼
ttss/catalog_service.py  ──► Scans installed SDKs + local models/TTS/* + models/cosyVoice/*
        │
        ├──► Python Nodes (nodes_tts.py, nodes_voice_clone.py, nodes_audio_dsp.py)
        │      • Exposes union COMBO choices so ComfyUI server validation always succeeds
        │      • Smart server-side fallback if an API call omits engine-specific voice/model
        │
        └──► Frontend JS (js/ttss_dynamic_ui.js)
               • Filters model / language / voice / preset combos live per selected engine
               • Filters Edge-TTS 315+ voices by selected language filter
               • Hides irrelevant widgets & unlinked input sockets cleanly (ComfyUI v1.x)
               • Displays live Engine Status Badge (🟢 / 🟡 / 🔴)
```

## Module Map

- **`__init__.py`**: Exports `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`, and `WEB_DIRECTORY = "./js"`.
- **`nodes.py`**: Aggregates the 9 active nodes and registers `/ttss/catalog` (plus `/ttss/engine_catalog` alias) on `PromptServer.instance.routes`.
- **`nodes_tts.py`**: `TTSSTextToSpeech` — 6-widget dynamic synthesis node (`text`, `engine`, `model`, `language`, `voice`, `speed`).
- **`nodes_voice_clone.py`**: `TTSSVoiceClone` (`vieneu`, `cosyvoice`) and `TTSSSpeechConversion` (`seed_vc`, `cosyvoice_vc`).
- **`nodes_audio_dsp.py`**: `TTSSLoadAudio`, `TTSSLoadSRT`, `TTSSEnhanceAudio`, `TTSSCombineAudio`, `TTSSPreviewAudio`, `TTSSSaveAudio`.
- **`ttss/constants.py`**: Active engine registries, dynamic VieNeu SDK preset voice loader (`load_vieneu_preset_voices()`), and language filters.
- **`ttss/catalog_service.py`**: Live readiness evaluation (Tier 0–3 precedence) and per-engine model/voice/language/visibility metadata builder.
- **`ttss/manager.py`**: Thread-safe `ModelManager` caching Kokoro, VieNeu (`v3turbo` GPU/ONNX & `v3nano`), CosyVoice 2/3 (local-first resolution), and Seed-VC (`SeedVCWrapper`).
- **`ttss/utils.py`**: Dynamic path resolution (`get_paths`, `discover_cosyvoice_models`), output path-traversal containment (`sanitize_output_audio_path`), PyAV/soundfile audio loading, studio DSP mastering (`enhance_audio_waveform`), and ComfyUI `AUDIO` tensor marshalling.
- **`ttss/engines/`**: `edge_tts_engine.py`, `vieneu_engine.py`, `kokoro_engine.py`, `cosyvoice_engine.py`.
- **`ttss/sts_engines/`**: `seed_vc_engine.py`, `cosyvoice_vc_engine.py`.
- **`ttss/vendor/`**: Vendored `cosyvoice`, `matcha`, and `seed_vc` runtimes (zero external repo cloning needed).
- **`js/ttss_dynamic_ui.js` & `js/ttss_audio_preview.js`**: ComfyUI v1.x dynamic widget/socket visibility, readiness badge, and inline HTML5 audio player.
- **`tests/test_unit_core.py` & `scripts/mutate_summary.py`**: Fast offline unit test suite and scoped `mutmut` mutation testing summary helper (`just quality`, `just mutate`).
