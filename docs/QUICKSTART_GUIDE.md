# ComfyUI-TTSS Quickstart Guide

## 1. Install ComfyUI-Safe Dependencies
Always dry-run before touching the ComfyUI host virtual environment:

```bash
uv pip install --dry-run -r requirements.txt
# Recommended minimal VieNeu install (avoids gradio bloat):
uv pip install sea-g2p kaldi-native-fbank
uv pip install --no-deps vieneu==3.8.7 edge-tts==7.4.2
```

## 2. Recommended Workflows (`06_audio_voice/tts_voice/`)
- **Vietnamese Cloud TTS + Seed-VC Timbre Cloning:** Open `TTS+voice+cloning.json` (`edge-tts` → `seed_vc` → `-1.0 dBFS` normalizer). You can also switch Stage 1 directly to `vieneu`, `kokoro`, or `cosyvoice` — `model`, `language`, and `voice` update dynamically.
- **100% Offline Vietnamese 48 kHz Voice Cloning:** Open `VieNeu_Vietnamese_Voice_Clone_Local.json` (`TTSSLoadAudio` 3–10s clip → `TTSSVoiceClone [vieneu v3-Turbo]` → `-1.0 dBFS` normalizer). Pick `VieNeu-v3-Turbo (48kHz — CPU/ONNX)` if your GPU is busy with image/video generation.

## 3. After Updating `ComfyUI-TTSS`
1. Restart ComfyUI so Python nodes, `/ttss/catalog`, and `js/ttss_dynamic_ui.js` reload cleanly.
2. Refresh your browser tab (`Ctrl+Shift+R`) and run `just sync-schemas` in `ComfyUI_wf_manager` to refresh live `/object_info`.
