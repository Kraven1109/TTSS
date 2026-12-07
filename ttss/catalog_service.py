"""
TTSS Dynamic Engine Catalog Service.
Computes live engine readiness, dynamically discovered local checkpoints, voices,
language filters, and per-node widget visibility metadata for both Python nodes and the JS frontend.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from .constants import (
    COSYVOICE_DEFAULT_MODELS,
    COSYVOICE_LANGUAGES,
    COSYVOICE_VOICES,
    DEPRECATED_ENGINES,
    EDGE_LANGUAGE_FILTERS,
    ENGINE_LANGUAGE_MAP,
    KOKORO_LANGS,
    KOKORO_VOICES,
    SEED_VC_PRESETS,
    STS_ENGINES,
    TTS_ENGINES,
    VIENEU_MODEL_LIST,
    VOICE_CLONE_ENGINES,
    load_vieneu_preset_voices,
)
from .utils import discover_cosyvoice_models, get_engine_import_error, get_paths, record_engine_import_error

AUTO_DOWNLOAD_ENGINES: set[str] = {
    "kokoro",
    "vieneu",
    "cosyvoice",
    "cosyvoice_vc",
    "seed_vc",
}

DISK_FOLDER_MAP: dict[str, list[str]] = {
    "kokoro": ["kokoro", "Kokoro"],
    "vieneu": ["vieneu", "VieNeu", "VieNeu-TTS"],
    "cosyvoice": ["CosyVoice", "cosyvoice"],
    "cosyvoice_vc": ["CosyVoice", "cosyvoice"],
    "seed_vc": ["Seed-VC", "seed_vc"],
}


class _DummyUnavailableEngine:
    """Fallback adapter representation when module import fails completely."""

    def __init__(self, name: str, err_msg: str) -> None:
        self.name = name
        self._err = err_msg

    def is_available(self) -> bool:
        return False

    def get_dependency_error(self) -> str:
        return self._err


def _safe_load_adapter(engine_id: str, loader_fn: Callable[[str], Any], models_dir: str) -> Any:
    """Safely initialize a lightweight engine adapter without loading VRAM weights."""
    try:
        return loader_fn(models_dir)
    except Exception as e:
        err_str = f"ModuleLoadError: {e!s}"
        record_engine_import_error(engine_id, err_str, engine_key=engine_id)
        return _DummyUnavailableEngine(engine_id, err_str)


def get_all_engine_instances(models_dir: str) -> dict[str, Any]:
    """Instantiate lightweight active engine adapters defensively without loading VRAM weights."""

    def _load_edge_tts(path: str) -> Any:
        from .engines.edge_tts_engine import EdgeTTSEngine
        return EdgeTTSEngine(path)

    def _load_vieneu(path: str) -> Any:
        from .engines.vieneu_engine import VieNeuEngine
        return VieNeuEngine(path)

    def _load_kokoro(path: str) -> Any:
        from .engines.kokoro_engine import KokoroEngine
        return KokoroEngine(path)

    def _load_cosyvoice(path: str) -> Any:
        from .engines.cosyvoice_engine import CosyVoiceEngine
        return CosyVoiceEngine(path)

    def _load_seed_vc(path: str) -> Any:
        from .sts_engines.seed_vc_engine import SeedVCEngine
        return SeedVCEngine(path)

    def _load_cosyvoice_vc(path: str) -> Any:
        from .sts_engines.cosyvoice_vc_engine import CosyVoiceVCEngine
        return CosyVoiceVCEngine(path)

    loaders: dict[str, Callable[[str], Any]] = {
        "edge-tts": _load_edge_tts,
        "vieneu": _load_vieneu,
        "kokoro": _load_kokoro,
        "cosyvoice": _load_cosyvoice,
        "seed_vc": _load_seed_vc,
        "cosyvoice_vc": _load_cosyvoice_vc,
    }

    return {eng_id: _safe_load_adapter(eng_id, fn, models_dir) for eng_id, fn in loaders.items()}


def _has_valid_disk_checkpoint(engine_id: str, models_dir: str) -> bool:
    """Check if a valid local model checkpoint exists on disk."""
    if engine_id in ("cosyvoice", "cosyvoice_vc"):
        return bool(discover_cosyvoice_models(models_dir))

    if engine_id == "seed_vc":
        dit_path = os.path.join(models_dir, "Seed-VC", "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
        return os.path.isfile(dit_path)

    if engine_id == "kokoro":
        return os.path.isfile(os.path.join(models_dir, "kokoro", "kokoro-v1.0.onnx"))

    if engine_id == "vieneu":
        # Check HF cache or local TTS/vieneu folder
        hf_hub = os.path.expanduser("~/.cache/huggingface/hub")
        if os.path.isdir(hf_hub):
            for name in os.listdir(hf_hub):
                if "vieneu" in name.lower():
                    return True

    for sub in DISK_FOLDER_MAP.get(engine_id, []):
        path = os.path.join(models_dir, sub)
        if os.path.isdir(path):
            try:
                with os.scandir(path) as it:
                    if any(it):
                        return True
            except OSError:
                continue
        elif os.path.isfile(path):
            return True
    return False


def evaluate_engine_status(engine_id: str, adapter: Any, models_dir: str) -> tuple[str, str | None]:
    """Evaluate engine readiness using strict Tier 0-3 precedence."""
    if not adapter.is_available():
        err_msg: str | None = (
            adapter.get_dependency_error() if hasattr(adapter, "get_dependency_error") else None
        ) or get_engine_import_error(engine_id)
        if not err_msg:
            err_msg = f"Missing required Python packages for {engine_id}."
        return "missing_dependencies", err_msg

    if engine_id == "edge-tts":
        return "installed", None

    if _has_valid_disk_checkpoint(engine_id, models_dir):
        return "installed", None

    if engine_id in AUTO_DOWNLOAD_ENGINES:
        return "downloadable", None

    return "manual_setup_required", None


def _group_edge_voices_by_language(edge_voices: list[str]) -> dict[str, list[str]]:
    """Build language-filtered Edge-TTS voice lists for instant UI filtering."""
    grouped: dict[str, list[str]] = {}
    for label, prefix in EDGE_LANGUAGE_FILTERS.items():
        if prefix is None:
            grouped[label] = list(edge_voices)
        else:
            matches = [v for v in edge_voices if v.lower().startswith(prefix.lower())]
            grouped[label] = matches if matches else list(edge_voices)
    return grouped


def _cosyvoice_model_options(models_dir: str) -> list[str]:
    """Return local discovered CosyVoice models first, followed by standard downloadable defaults."""
    local = list(discover_cosyvoice_models(models_dir).keys())
    for name in COSYVOICE_DEFAULT_MODELS:
        if name not in local:
            local.append(name)
    return local


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_engine_catalog(models_dir: str | None = None) -> dict[str, Any]:
    """Build full dynamic catalog (status, models, voices, language filters, widget rules)."""
    if not models_dir:
        _, _, models_dir, *_ = get_paths()
    os.makedirs(models_dir, exist_ok=True)

    adapters = get_all_engine_instances(models_dir)
    cosyvoice_models = _cosyvoice_model_options(models_dir)
    vieneu_voices = load_vieneu_preset_voices()

    edge_adapter = adapters.get("edge-tts")
    edge_voices: list[str] = (
        edge_adapter.get_voices()
        if edge_adapter is not None and hasattr(edge_adapter, "get_voices")
        else ["vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural", "en-US-AriaNeural"]
    )
    edge_voices_by_lang = _group_edge_voices_by_language(edge_voices)

    default_edge_voice = (
        "vi-VN-NamMinhNeural" if "vi-VN-NamMinhNeural" in edge_voices else edge_voices[0]
    )
    default_vieneu_voice = next(
        (v for v in vieneu_voices if "Hải Đăng" in v),
        vieneu_voices[1] if len(vieneu_voices) > 1 else vieneu_voices[0],
    )

    per_engine_meta: dict[str, dict[str, Any]] = {
        "edge-tts": {
            "models": ["default"],
            "default_model": "default",
            "languages": list(EDGE_LANGUAGE_FILTERS.keys()),
            "default_language": "Vietnamese (vi-VN)",
            "voices": edge_voices,
            "voices_by_language": edge_voices_by_lang,
            "default_voice": default_edge_voice,
            "visible_tts_widgets": ["language", "voice"],
            "supports_voice_cloning": False,
        },
        "vieneu": {
            "models": list(VIENEU_MODEL_LIST),
            "default_model": VIENEU_MODEL_LIST[0],
            "languages": ["Vietnamese"],
            "default_language": "Vietnamese",
            "voices": vieneu_voices,
            "default_voice": default_vieneu_voice,
            "visible_tts_widgets": ["model", "voice"],
            "visible_clone_widgets": ["model"],
            "supports_voice_cloning": True,
        },
        "kokoro": {
            "models": ["kokoro-v1.0-onnx"],
            "default_model": "kokoro-v1.0-onnx",
            "languages": list(KOKORO_LANGS.keys()),
            "default_language": "a",
            "voices": list(KOKORO_VOICES),
            "default_voice": "af_heart",
            "visible_tts_widgets": ["language", "voice"],
            "supports_voice_cloning": False,
        },
        "cosyvoice": {
            "models": cosyvoice_models,
            "default_model": cosyvoice_models[0],
            "languages": list(COSYVOICE_LANGUAGES),
            "default_language": "Auto",
            "voices": list(COSYVOICE_VOICES),
            "default_voice": "cross_lingual",
            "visible_tts_widgets": ["model", "language", "voice"],
            "visible_clone_widgets": ["model", "language", "prompt_text", "instruct_text"],
            "supports_voice_cloning": True,
        },
        "seed_vc": {
            "models": list(SEED_VC_PRESETS),
            "default_model": "whisper_small_wavenet",
            "languages": ["Auto"],
            "default_language": "Auto",
            "voices": [],
            "default_voice": "",
            "visible_sts_widgets": ["preset", "diffusion_steps"],
            "supports_voice_cloning": True,
        },
        "cosyvoice_vc": {
            "models": cosyvoice_models,
            "default_model": cosyvoice_models[0],
            "languages": list(COSYVOICE_LANGUAGES),
            "default_language": "Auto",
            "voices": [],
            "default_voice": "",
            "visible_sts_widgets": ["preset"],
            "supports_voice_cloning": True,
        },
    }

    catalog_entries: dict[str, Any] = {}
    for engine_id in TTS_ENGINES + STS_ENGINES:
        adapter = adapters.get(engine_id)
        if not adapter:
            continue
        status, err_msg = evaluate_engine_status(engine_id, adapter, models_dir)
        meta = per_engine_meta.get(engine_id, {})
        catalog_entries[engine_id] = {
            "engine_id": engine_id,
            "engine_type": "tts" if engine_id in TTS_ENGINES else "sts",
            "status": status,
            "error_details": err_msg,
            "supported_languages": ENGINE_LANGUAGE_MAP.get(engine_id, ["Auto"]),
            **meta,
        }

    return {
        "tts_engines": list(TTS_ENGINES),
        "voice_clone_engines": list(VOICE_CLONE_ENGINES),
        "sts_engines": list(STS_ENGINES),
        "deprecated_engines": dict(DEPRECATED_ENGINES),
        "engines": catalog_entries,
        "unions": {
            "tts_models": _dedupe([m for e in TTS_ENGINES for m in per_engine_meta[e]["models"]]),
            "tts_languages": _dedupe([l for e in TTS_ENGINES for l in per_engine_meta[e]["languages"]]),
            "tts_voices": _dedupe([v for e in TTS_ENGINES for v in per_engine_meta[e]["voices"]]),
            "clone_models": _dedupe([m for e in VOICE_CLONE_ENGINES for m in per_engine_meta[e]["models"]]),
            "clone_languages": _dedupe([l for e in VOICE_CLONE_ENGINES for l in per_engine_meta[e]["languages"]]),
            "sts_presets": _dedupe([m for e in STS_ENGINES for m in per_engine_meta[e]["models"]]),
        },
        "timestamp": time.time(),
    }
