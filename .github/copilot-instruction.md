# Copilot / AI Agent Instructions for TTSS

## Project Overview
TTSS is a ComfyUI custom node package for multi-engine text-to-speech synthesis with voice design and cloning.
Here is the concise, AI-optimized breakdown of your project:

### 🚀 Project: TTSS (Text-To-Speech Synthesis)

* **Function:** ComfyUI custom nodes for multi-engine TTS, Voice Design, and Cloning.
* **Package Manager:** **`uv`** (Always use `uv sync` for dependency management).
* **Deployment:** Loaded via **Symlink** in `custom_nodes/`. Do not duplicate files.

### ComfyUI Root Folder (ComfyUI Portable)

* **Windows:** `<ComfyUI_Root>` (e.g. `D:\Apps\ComfyUI_portable`)
* **Linux:** `<ComfyUI_Root>` (e.g. `/path/to/ComfyUI_portable`)
* **Node Location:** Source code is symlinked to `[ComfyUI_Root]/custom_nodes/ComfyUI-TTSS`.

### 🤖 AI Copilot Instructions

* **Development:** Edit files in the source directory; changes reflect via symlink.
* **Dependencies:** When adding features, update `pyproject.toml` and trigger `uv sync`.
* **Context:** Assume a portable ComfyUI environment managed by `uv`.



**Supported TTS Engines:**
- `edge-tts` - Microsoft Edge TTS (online, 550+ voices, free)
- `kokoro` - Lightweight neural TTS (82M params, fast, ONNX)
- `orpheus` - SOTA LLM-based TTS with emotion tags (3B params, llama.cpp)
- `csm` - Conversational Speech Model (1B params, HuggingFace)
- `qwen3-tts` - Premium multilingual TTS with voice design & clone (0.6B/1.7B)

## Project Structure
\`\`\`
ComfyUI-TTSS/
├── __init__.py           # ComfyUI node registration
├── nodes.py              # Node implementations (8 nodes)
├── requirements.txt      # Dependencies
├── README.md             # Documentation
├── ttss/                 # Core module
│   ├── __init__.py       # Module exports
│   ├── constants.py      # Voice definitions, model configs
│   ├── manager.py        # Model caching & management
│   ├── utils.py          # Path utilities, text processing
│   └── engines/          # TTS engine implementations
│       ├── __init__.py   # TTSEngine base class
│       ├── edge_tts_engine.py
│       ├── kokoro_engine.py
│       ├── orpheus_engine.py
│       ├── csm_engine.py
│       └── qwen3_tts_engine.py
├── web/ttss.js           # Frontend audio preview
├── examples/             # Example workflows
└── .github/              # GitHub configs
\`\`\`

## Model Directory (ComfyUI Convention)
\`\`\`
ComfyUI/models/TTS/
├── kokoro/              # Kokoro ONNX models (~300MB)
├── orpheus/             # Orpheus GGUF models (~3GB)
├── csm/                 # CSM HuggingFace models (~4GB)
├── Qwen3-TTS/           # Qwen3-TTS models (~2-4GB each)
└── reference_audio/     # Voice cloning reference files
\`\`\`

## Node Classes

| Node | Purpose | Engine Support |
|------|---------|----------------|
| `TTSSTextToSpeech` | Main TTS synthesis | All 5 engines |
| `TTSSQwen3VoiceDesign` | Create voices from descriptions | Qwen3-TTS |
| `TTSSQwen3VoiceClone` | Clone voices from audio | Qwen3-TTS |
| `TTSSLoadAudio` | Load audio files | - |
| `TTSSLoadSRT` | Load SRT subtitles | - |
| `TTSSPreviewAudio` | Audio preview in UI | - |
| `TTSSCombineAudio` | Merge audio files | - |
| `TTSSSaveAudio` | Save with format | - |

## Engine Constants

### Qwen3-TTS Speakers (9 premium voices)
\`\`\`python
QWEN3_TTS_SPEAKERS = [
    "Vivian", "Serena", "Mia", "Isabelle",  # Female
    "Ryan", "Aiden", "Lucas", "Ethan", "Noah"  # Male
]
\`\`\`

### Qwen3-TTS Languages (10 languages)
\`\`\`python
QWEN3_TTS_LANGUAGES = [
    "Auto", "English", "Chinese", "Japanese", "Korean",
    "French", "German", "Spanish", "Italian", "Portuguese", "Russian"
]
\`\`\`

### Qwen3-TTS Models
\`\`\`python
QWEN3_TTS_MODELS = {
    "CustomVoice-1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "CustomVoice-0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "VoiceDesign-1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "Base-1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Base-0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}
\`\`\`

## Key Code Patterns

### Multi-Engine TTS Pattern
\`\`\`python
def synthesize(self, text, engine, speed, ...):
    if engine == "edge-tts":
        self._synth_edge(text, output_file, edge_voice, speed)
    elif engine == "kokoro":
        self._synth_kokoro(text, output_file, kokoro_voice, kokoro_lang, speed)
    elif engine == "orpheus":
        self._synth_orpheus(text, output_file, orpheus_lang, orpheus_voice, speed, quality)
    elif engine == "csm":
        self._synth_csm(text, output_file, csm_voice, context_audio)
    elif engine == "qwen3-tts":
        self._synth_qwen3(text, output_file, qwen3_model, qwen3_speaker, ...)
\`\`\`

### Qwen3-TTS Engine Pattern
\`\`\`python
from qwen_tts import QwenTTS

class Qwen3TTSEngine:
    def synthesize(self, text, output_file, speaker, model, language, instruct, attention):
        tts = QwenTTS(model_name=QWEN3_TTS_MODELS[model])
        audio = tts.synthesize(text, speaker=speaker, instruct=instruct)
        audio.export(output_file, format="wav")
    
    def synthesize_voice_design(self, text, output_file, voice_description, language, attention):
        tts = QwenTTS(model_name=QWEN3_TTS_MODELS["VoiceDesign-1.7B"])
        audio = tts.synthesize_design(text, voice_prompt=voice_description)
        audio.export(output_file, format="wav")
    
    def synthesize_voice_clone(self, text, output_file, ref_audio, ref_text, model, language, attention):
        tts = QwenTTS(model_name=QWEN3_TTS_MODELS[model])
        audio = tts.synthesize_clone(text, ref_audio=ref_audio, ref_text=ref_text)
        audio.export(output_file, format="wav")
\`\`\`

### ComfyUI Node Pattern
\`\`\`python
class MyNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"input_name": ("TYPE", {"default": value})}}
    
    RETURN_TYPES = ("OUTPUT_TYPE",)
    FUNCTION = "method_name"
    CATEGORY = "🔊 TTSS"
    
    def method_name(self, input_name):
        return (result,)
\`\`\`

## Developer Workflows

### Run Python files (ComfyUI embedded Python)
\`\`\`bash
/path/to/ComfyUI/python_embeded/python <file>.py
\`\`\`

### Install dependencies
\`\`\`bash
/path/to/ComfyUI/python_embeded/python -m pip install -r requirements.txt
\`\`\`

### Test node import
\`\`\`bash
python -c "from ttss.engines.qwen3_tts_engine import Qwen3TTSEngine; print('OK')"
\`\`\`

## Attention Backend Selection

Qwen3-TTS supports multiple attention backends (auto-fallback):
1. `flash_attention_2` - Fastest (requires flash-attn, CUDA, Ampere+ GPU)
2. `sdpa` - PyTorch 2.0+ native
3. `sage_attn` - Alternative fast attention
4. `eager` - Always works, slower

## Editing Rules

1. Keep engine logic in `ttss/engines/`, node logic in `nodes.py`
2. Use `folder_paths.models_dir` for model paths
3. Category prefix: `"🔊 TTSS"` for all nodes
4. Display name prefix: `"TTSS "` for searchability
5. Return tuples from node methods: `return (result,)`
6. Cache models in ModelManager for memory efficiency

## Dependencies

**Required:**
- pydub (audio processing)
- srt (subtitle parsing)
- soundfile, scipy, numpy (audio I/O)

**Optional (per engine):**
- edge-tts (Microsoft TTS)
- kokoro-onnx (Kokoro ONNX)
- orpheus-cpp + llama-cpp-python (Orpheus)
- transformers + torchaudio (CSM)
- qwen-tts (Qwen3-TTS)
