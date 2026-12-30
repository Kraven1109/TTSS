"""
TTSS Constants - Canonical engine registries, dynamic voice helpers, and configurations.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

# =============================================================================
# Active Engine Registries (Verified ComfyUI-Safe on Python 3.13 / PyTorch 2.14)
# =============================================================================
TTS_ENGINES: list[str] = [
    "edge-tts",
    "vieneu",
    "kokoro",
    "cosyvoice",
]

VOICE_CLONE_ENGINES: list[str] = [
    "vieneu",
    "cosyvoice",
]

STS_ENGINES: list[str] = [
    "seed_vc",
    "cosyvoice_vc",
]

# Documented deprecated engines (for clear diagnostics if an older workflow references them)
DEPRECATED_ENGINES: dict[str, str] = {
    "qwen3-tts": "Deprecated: qwen-tts==0.1.1 forces transformers==4.57.3 downgrade (breaks ComfyUI transformers 5.x) and produces Chinese-accented Vietnamese.",
    "csm": "Deprecated: Sesame CSM-1B is obsolete English-only (7.8 GB); use kokoro, vieneu, or cosyvoice.",
    "orpheus": "Deprecated: Orpheus 3B required legacy Windows llama.cpp GGUF paths and has no Vietnamese support.",
    "fish_speech_s2": "Deprecated: fish-speech package forces 13 core ComfyUI dependency downgrades (numpy, pydantic, protobuf, etc.).",
    "chatterbox_tts": "Deprecated: chatterbox-tts forces torch/torchaudio/transformers/triton downgrades and failed Vietnamese tone benchmarks.",
    "chatterbox_sts": "Deprecated: chatterbox-tts forces core ComfyUI downgrades; use seed_vc or cosyvoice_vc instead.",
    "indextts_2": "Deprecated: placeholder registry entry with no native engine implementation.",
}

# =============================================================================
# Edge-TTS Configuration (Microsoft Neural Cloud)
# =============================================================================
EDGE_LANGUAGE_FILTERS: dict[str, str | None] = {
    "Vietnamese (vi-VN)": "vi-",
    "English (en-US/GB/AU)": "en-",
    "Chinese (zh-CN/TW/HK)": "zh-",
    "Japanese (ja-JP)": "ja-",
    "Korean (ko-KR)": "ko-",
    "French (fr-FR)": "fr-",
    "German (de-DE)": "de-",
    "Spanish (es-ES/MX)": "es-",
    "All Languages": None,
}

# =============================================================================
# VieNeu-TTS Configuration (Native Vietnamese 48kHz Turbo & 24kHz Nano)
# =============================================================================
VIENEU_MODELS: dict[str, dict[str, str]] = {
    "VieNeu-v3-Turbo (48kHz — Auto GPU/CPU)": {
        "mode": "v3turbo",
        "backend": "auto",
        "device": "auto",
    },
    "VieNeu-v3-Turbo (48kHz — CPU/ONNX)": {
        "mode": "v3turbo",
        "backend": "onnx",
        "device": "cpu",
    },
    "VieNeu-v3-Nano (24kHz — Fast CPU/ONNX)": {
        "mode": "v3nano",
        "backend": "onnx",
        "device": "cpu",
    },
}

VIENEU_MODEL_LIST: list[str] = list(VIENEU_MODELS.keys())

VIENEU_EMOTIONS: list[str] = [
    "[cười]",
    "[thở dài]",
    "[hắng giọng]",
]

FALLBACK_VIENEU_VOICES: list[str] = [
    "zero_shot",
    "⭐ Hải Đăng — Nam · Bắc · Phong cách tự nhiên",
    "⭐ Trúc Ly — Nữ · Bắc · Phong cách tự nhiên",
    "⭐ Thiện Minh — Nam · Bắc · Phong cách kể chuyện",
    "⭐ Mai Anh — Nữ · Bắc · Phong cách tin tức",
    "⭐ Thùy Dung — Nữ · Nam · Phong cách tin tức",
    "⭐ Quang Sơn — Nam · Trung · Phong cách tự nhiên",
    "⭐ Ngọc Trân — Nữ · Trung · Phong cách tự nhiên",
    "Xuân Vĩnh — Nam · Bắc · Phong cách tự nhiên",
    "Thái Sơn — Nam · Nam · Phong cách kể chuyện",
    "Minh Triết — Nam · Nam · Phong cách tin tức",
    "Thục Đoan — Nữ · Nam · Phong cách kể chuyện",
    "Minh Đức — Nam · Bắc · Phong cách tin tức",
    "Phạm Tuyên — Nam · Bắc · Phong cách tự nhiên",
    "Thanh Bình — Nam · Bắc · Phong cách kể chuyện",
    "Ngọc Linh — Nữ · Bắc · Phong cách kể chuyện",
    "Đoan Trang — Nữ · Bắc · Phong cách tự nhiên",
]


def load_vieneu_preset_voices() -> list[str]:
    """Dynamically load VieNeu v3 Turbo preset voices directly from installed SDK metadata without loading weights."""
    try:
        import vieneu  # type: ignore[import-not-found]

        assets_file = pathlib.Path(vieneu.__file__).parent / "assets" / "voices_v3_turbo.json"
        if assets_file.is_file():
            data: dict[str, Any] = json.loads(assets_file.read_text(encoding="utf-8"))
            presets: dict[str, dict[str, Any]] = data.get("presets", {})
            if presets:
                sorted_items = sorted(
                    presets.items(),
                    key=lambda kv: (kv[1].get("featured") is None, kv[1].get("featured") or 999),
                )
                voices: list[str] = ["zero_shot"]
                for name, meta in sorted_items:
                    desc = str(meta.get("description", "")).strip()
                    label = f"{name} — {desc}" if desc else name
                    if meta.get("featured") is not None:
                        label = f"⭐ {label}"
                    voices.append(label)
                return voices
    except Exception:
        pass
    return list(FALLBACK_VIENEU_VOICES)


CONFIRMED_PRESET_VOICES: list[str] = load_vieneu_preset_voices()

# =============================================================================
# Kokoro TTS Configuration (82M params, ONNX)
# =============================================================================
KOKORO_VOICES: list[str] = [
    # American English
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    # British English
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
]

KOKORO_LANGS: dict[str, str] = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}

KOKORO_REPO_ID: str = "onnx-community/Kokoro-82M-v1.0-ONNX"

# =============================================================================
# CosyVoice 2 & 3 Configuration (FunAudioLLM)
# =============================================================================
COSYVOICE_DEFAULT_MODELS: dict[str, str] = {
    "Fun-CosyVoice3-0.5B": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    "CosyVoice2-0.5B": "FunAudioLLM/CosyVoice2-0.5B",
}

COSYVOICE_VOICES: list[str] = [
    "cross_lingual",
    "zero_shot",
    "中文女",
    "中文男",
    "英文女",
    "英文男",
    "日语男",
    "粤语女",
    "韩语女",
]

COSYVOICE_LANGUAGES: list[str] = [
    "Auto",
    "English",
    "Chinese",
    "Japanese",
    "Korean",
    "Cantonese",
]

# =============================================================================
# Speech-to-Speech (STS) Voice Conversion Configurations
# =============================================================================
SEED_VC_PRESETS: list[str] = [
    "seed_vc_v2 (SoTA Timbre)",
    "seed_vc_v2_style (Timbre + Style/Accent)",
    "seed_vc_v1_whisper (Classic 22kHz)",
]

# =============================================================================
# Unified Engine -> Language Capability Map
# =============================================================================
ENGINE_LANGUAGE_MAP: dict[str, list[str]] = {
    "edge-tts": list(EDGE_LANGUAGE_FILTERS.keys()),
    "vieneu": ["Vietnamese"],
    "kokoro": list(KOKORO_LANGS.keys()),
    "cosyvoice": COSYVOICE_LANGUAGES,
    "seed_vc": ["Auto"],
    "cosyvoice_vc": COSYVOICE_LANGUAGES,
}
