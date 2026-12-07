# ComfyUI-TTSS Quickstart Guide

## 1. Install ComfyUI-Safe Dependencies
Always dry-run before touching the ComfyUI host virtual environment:

```bash
uv pip install --dry-run -r requirements.txt
# Recommended minimal VieNeu install (avoids gradio bloat):
uv pip install sea-g2p kaldi-native-fbank
uv pip install --no-deps vieneu==3.8.7 edge-tts==7.4.2
```

## 2. Recommended Workflows (`06_audio_voice/`)
- **Dynamic TTS + STS Voice Conversion (`tts_voice/TTS+voice+cloning.json`):**
  - **Vietnamese STS (Default):** `sts_engine = cosyvoice_vc` (`Fun-CosyVoice3-0.5B`) — preserves all 6 Vietnamese tones & Southern accents cleanly (pair with same-gender Stage 1 voice: `vieneu` Southern `Adam`/`Thục Đoan` or `edge-tts` `NamMinhNeural`/`HoaiMyNeural`).
  - **English STS:** switch `sts_engine = seed_vc` (`seed_vc_v2 (SoTA Timbre)` or `seed_vc_v2_style`).
- **100% Offline Vietnamese 48 kHz Voice Cloning (`tts_voice/VieNeu_Vietnamese_Voice_Clone_Local.json`):** `TTSSLoadAudio` (3–8s clean clip + matching `prompt_text`) → `TTSSVoiceClone [vieneu v3-Turbo]` → `-1.0 dBFS` normalizer. Pick `VieNeu-v3-Turbo (48kHz — CPU/ONNX)` if your GPU is busy.
- **Companion Native Music & Cinematic SFX Studios (`music_sfx/`):**
  - `ACE_Step_1.5_XL_Turbo_Song_Studio.json` — Full 48 kHz stereo AI song generation (51 languages incl. `vi`) in 8 steps.
  - `ACE_Step_1.5_Song_Cover_Remix_Studio.json` — Native audio-to-audio song cover/remix (`ReferenceTimbreAudio`, `is_covers=True`).
  - `Stable_Audio_3_Cinematic_SFX_Studio.json` — 44.1 kHz stereo cinematic Foley, horror screams, and dramatic vocalizations in 8 LCM steps.

## 3. After Updating `ComfyUI-TTSS`
1. Restart ComfyUI so Python nodes, `/ttss/catalog`, and `js/ttss_dynamic_ui.js` reload cleanly.
2. Refresh your browser tab (`Ctrl+Shift+R`) and run `just sync-schemas` in `ComfyUI_wf_manager` to refresh live `/object_info`.
