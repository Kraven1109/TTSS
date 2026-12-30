# ComfyUI-TTSS Quickstart Guide

## 1. Install ComfyUI-Safe Dependencies
Clone into `ComfyUI/custom_nodes/` and dry-run before modifying the ComfyUI host virtual environment:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Kraven1109/TTSS.git comfyUI-TTSS
cd comfyUI-TTSS

uv pip install --dry-run -r requirements.txt
# Recommended minimal VieNeu install (avoids extra UI bloat):
uv pip install sea-g2p kaldi-native-fbank
uv pip install --no-deps vieneu==3.8.7 edge-tts==7.4.2
```

## 2. Load the Included Studio Workflow
Import [`examples/TTS_voice_cloning_studio_workflow.json`](../examples/TTS_voice_cloning_studio_workflow.json) directly into ComfyUI to explore the full TTS + Zero-Shot Voice Cloning + STS mastering pipeline.

## 3. Recommended Engine Recipes
- **Offline Vietnamese TTS & 48 kHz Voice Cloning (`vieneu`):**
  - Use `TTSSTextToSpeech` with `engine = vieneu` and any of the 25 Bắc/Trung/Nam preset voices, or connect a 3–8s clean reference clip to `TTSSVoiceClone` (`VieNeu-v3-Turbo`).
  - Pick `VieNeu-v3-Turbo (48kHz — CPU/ONNX)` when your GPU is busy with image/video generation.
- **Vietnamese & Tonal Language STS (`cosyvoice_vc`):**
  - In `TTSSSpeechConversion`, set `sts_engine = cosyvoice_vc` (`Fun-CosyVoice3-0.5B`) and pair with a same-gender Stage 1 source voice (`vieneu` or `edge-tts`).
- **English Zero-Shot STS (`seed_vc`):**
  - In `TTSSSpeechConversion`, set `sts_engine = seed_vc` with `seed_vc_v2 (SoTA Timbre)` or `seed_vc_v2_style`.
- **Fast Offline English CPU TTS (`kokoro`) / Cloud Multilingual (`edge-tts`):**
  - Select `kokoro` for ~0.2–1.5s offline English CPU synthesis, or `edge-tts` for 315+ cloud neural voices filtered by language.

## 4. After Updating `ComfyUI-TTSS`
1. Restart ComfyUI so Python nodes, `/ttss/catalog`, and `js/ttss_dynamic_ui.js` reload cleanly.
2. Hard-refresh your browser tab (`Ctrl+Shift+R`) to load updated frontend scripts.
