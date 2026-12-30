"""
TTSS Voice Cloning & Speech-to-Speech (STS) Module.
Provides dynamic zero-shot voice cloning (VieNeu-TTS v3, CosyVoice 2/3)
and studio timbre transfer (Seed-VC, CosyVoice VC).
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

try:
    from .ttss.catalog_service import build_engine_catalog
    from .ttss.constants import DEPRECATED_ENGINES, STS_ENGINES, VOICE_CLONE_ENGINES
    from .ttss.utils import create_comfy_audio_output, get_paths, validate_and_resolve_audio
except ImportError:
    from ttss.catalog_service import build_engine_catalog
    from ttss.constants import DEPRECATED_ENGINES, STS_ENGINES, VOICE_CLONE_ENGINES
    from ttss.utils import create_comfy_audio_output, get_paths, validate_and_resolve_audio


class TTSSSpeechConversion:
    """Speech-to-Speech (STS / Voice Conversion) Node with dynamic engine presets."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        catalog = build_engine_catalog()
        sts_presets = catalog["unions"]["sts_presets"] or ["whisper_small_wavenet", "xlsr_tiny"]

        return {
            "required": {
                "sts_engine": (list(STS_ENGINES), {"default": "seed_vc"}),
                "source_audio": ("AUDIO",),
                "reference_audio": ("AUDIO",),
            },
            "optional": {
                "preset": (sts_presets, {"default": sts_presets[0]}),
                "diffusion_steps": ("INT", {"default": 30, "min": 1, "max": 100, "step": 1}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("converted_audio", "converted_audio_path")
    FUNCTION = "convert_speech"
    CATEGORY = "🔊 TTSS"

    def convert_speech(
        self,
        sts_engine: str,
        source_audio: Any,
        reference_audio: Any,
        preset: str = "whisper_small_wavenet",
        diffusion_steps: int = 30,
        speed: float = 1.0,
    ) -> tuple[dict[str, Any], str]:
        """Execute speech-to-speech timbre transfer."""
        if sts_engine in DEPRECATED_ENGINES:
            raise ValueError(f"[TTSS] STS engine '{sts_engine}' is deprecated. {DEPRECATED_ENGINES[sts_engine]}")

        _, output_path, tts_models_path, *_ = get_paths()
        os.makedirs(output_path, exist_ok=True)

        source_audio_path = validate_and_resolve_audio(source_audio, param_name="source_audio", required=True)
        reference_audio_path = validate_and_resolve_audio(reference_audio, param_name="reference_audio", required=True)
        assert source_audio_path is not None and reference_audio_path is not None

        file_hash = hashlib.md5(
            f"{sts_engine}_{source_audio_path}_{reference_audio_path}_{time.time()}".encode()
        ).hexdigest()[:8]
        out_file = os.path.join(output_path, f"sts_{sts_engine}_{file_hash}.wav")

        print(
            f"[TTSS] Running Speech-to-Speech conversion: engine='{sts_engine}', preset='{preset}', steps={diffusion_steps}"
        )

        if sts_engine == "seed_vc":
            try:
                from .ttss.sts_engines.seed_vc_engine import SeedVCEngine
            except ImportError:
                from ttss.sts_engines.seed_vc_engine import SeedVCEngine

            inst = SeedVCEngine(tts_models_path)
            if not inst.is_available():
                raise RuntimeError(f"[TTSS] Seed-VC engine is not available: {inst.get_dependency_error()}")
            valid_presets = inst.get_models()
            resolved_preset = preset if preset in valid_presets else valid_presets[0]
            inst.convert(
                source_audio=source_audio_path,
                reference_audio=reference_audio_path,
                output_file=out_file,
                preset=resolved_preset,
                diffusion_steps=diffusion_steps,
                speed=speed,
            )

        elif sts_engine == "cosyvoice_vc":
            try:
                from .ttss.sts_engines.cosyvoice_vc_engine import CosyVoiceVCEngine
            except ImportError:
                from ttss.sts_engines.cosyvoice_vc_engine import CosyVoiceVCEngine

            inst = CosyVoiceVCEngine(tts_models_path)
            if not inst.is_available():
                raise RuntimeError(f"[TTSS] CosyVoice-VC engine is not available: {inst.get_dependency_error()}")
            valid_models = inst.get_models()
            resolved_model = preset if preset in valid_models else valid_models[0]
            inst.convert(
                source_audio=source_audio_path,
                reference_audio=reference_audio_path,
                output_file=out_file,
                model=resolved_model,
                speed=speed,
            )

        else:
            raise ValueError(f"[TTSS] Unsupported STS engine: '{sts_engine}'. Active engines: {STS_ENGINES}")

        if not os.path.exists(out_file) or os.path.getsize(out_file) == 0:
            raise RuntimeError(f"[TTSS] STS conversion failed to produce output file: {out_file}")

        return create_comfy_audio_output(out_file)


class TTSSVoiceClone:
    """Unified Zero-Shot Voice Clone Node (Text + Reference Audio -> Audio)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        catalog = build_engine_catalog()
        unions = catalog["unions"]
        clone_models = unions["clone_models"] or ["VieNeu-v3-Turbo (48kHz — Auto GPU/CPU)"]
        clone_languages = unions["clone_languages"] or ["Vietnamese", "Auto"]

        return {
            "required": {
                "engine": (list(VOICE_CLONE_ENGINES), {"default": "vieneu"}),
                "model": (clone_models, {"default": clone_models[0]}),
                "language": (clone_languages, {"default": "Vietnamese"}),
                "text": (
                    "STRING",
                    {
                        "default": "Xin chào, đây là bản mẫu thử nghiệm nhân bản giọng nói cục bộ.",
                        "multiline": True,
                    },
                ),
                "reference_audio": ("AUDIO",),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "prompt_text": ("STRING", {"default": "", "multiline": False}),
                "instruct_text": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("audio", "audio_path")
    FUNCTION = "clone_voice"
    CATEGORY = "🔊 TTSS"

    def clone_voice(
        self,
        engine: str,
        model: str,
        language: str,
        text: str,
        reference_audio: Any,
        speed: float = 1.0,
        prompt_text: str = "",
        instruct_text: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Execute zero-shot voice cloning."""
        if engine in DEPRECATED_ENGINES:
            raise ValueError(f"[TTSS] Cloning engine '{engine}' is deprecated. {DEPRECATED_ENGINES[engine]}")

        _, output_path, tts_models_path, *_ = get_paths()
        os.makedirs(output_path, exist_ok=True)

        ref_path = validate_and_resolve_audio(reference_audio, param_name="reference_audio", required=True)
        assert ref_path is not None

        file_hash = hashlib.md5(f"{engine}_{model}_{text[:40]}_{ref_path}_{time.time()}".encode()).hexdigest()[:8]
        out_file = os.path.join(output_path, f"clone_{engine}_{file_hash}.wav")

        print(f"[TTSS] Zero-shot voice cloning: engine='{engine}', model='{model}', language='{language}'")

        if engine == "vieneu":
            try:
                from .ttss.engines.vieneu_engine import VieNeuEngine
            except ImportError:
                from ttss.engines.vieneu_engine import VieNeuEngine

            inst = VieNeuEngine(tts_models_path)
            valid_models = inst.get_models()
            resolved_model = model if model in valid_models else valid_models[0]
            inst.synthesize(
                text=text,
                output_file=out_file,
                model_variant=resolved_model,
                voice="zero_shot",
                speed=speed,
                reference_audio=ref_path,
            )

        elif engine == "cosyvoice":
            try:
                from .ttss.engines.cosyvoice_engine import CosyVoiceEngine
            except ImportError:
                from ttss.engines.cosyvoice_engine import CosyVoiceEngine

            inst = CosyVoiceEngine(tts_models_path)
            valid_models = inst.get_models()
            resolved_model = model if model in valid_models else valid_models[0]
            inst.synthesize(
                text=text,
                output_file=out_file,
                model=resolved_model,
                speed=speed,
                reference_audio=ref_path,
                prompt_text=prompt_text,
                instruct_text=instruct_text,
            )

        else:
            raise ValueError(f"[TTSS] Unsupported cloning engine: '{engine}'. Active engines: {VOICE_CLONE_ENGINES}")

        if not os.path.exists(out_file) or os.path.getsize(out_file) == 0:
            raise RuntimeError(f"[TTSS] Voice cloning failed to produce output file: {out_file}")

        return create_comfy_audio_output(out_file)
