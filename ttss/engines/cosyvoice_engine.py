"""
CosyVoice TTS Engine - Zero-Shot Voice Cloning, Cross-Lingual, and Instruct-based speech synthesis.
Supports locally discovered CosyVoice 2 and CosyVoice 3 checkpoints (Fun-CosyVoice3-0.5B, CosyVoice2-0.5B).
"""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any

import torch

from ..constants import COSYVOICE_DEFAULT_MODELS, COSYVOICE_VOICES
from ..manager import MODEL_MANAGER
from ..utils import discover_cosyvoice_models, get_engine_models_dir, resolve_engine_import
from . import TTSEngine


class CosyVoiceEngine(TTSEngine):
    """Native engine adapter for Alibaba CosyVoice supporting zero-shot voice cloning."""

    name: str = "cosyvoice"
    supports_voice_cloning: bool = True
    supports_emotion_tags: bool = True
    supports_streaming: bool = True
    requires_gpu: bool = True

    def __init__(self, models_path: str = "") -> None:
        self.models_path: str = models_path
        self.default_model: str = self.get_models()[0]
        if models_path:
            os.makedirs(os.path.join(models_path, "CosyVoice"), exist_ok=True)
        else:
            get_engine_models_dir("CosyVoice")

    def is_available(self) -> bool:
        """Check if cosyvoice is available either in site-packages or vendor fallback paths."""
        return resolve_engine_import(
            "cosyvoice.cli.cosyvoice",
            ["comfyui_fl-cosyvoice3", "CosyVoice", "ComfyUI-CosyVoice"],
            engine_key=self.name,
        )

    def get_models(self) -> list[str]:
        """Dynamically list local CosyVoice checkpoints first, followed by standard downloadable defaults."""
        discovered = list(discover_cosyvoice_models(self.models_path or None).keys())
        for name in COSYVOICE_DEFAULT_MODELS:
            if name not in discovered:
                discovered.append(name)
        return discovered

    def get_voices(self) -> list[str]:
        """Get pre-trained speaker IDs and zero-shot modes."""
        return list(COSYVOICE_VOICES)

    def synthesize(
        self,
        text: str,
        output_file: str,
        voice: str = "cross_lingual",
        speed: float = 1.0,
        **kwargs: Any,
    ) -> str:
        """Synthesize audio using CosyVoice with zero-shot voice cloning or instruction style control."""
        if not self.is_available():
            raise RuntimeError(
                "CosyVoice library is not available in environment or vendor fallbacks. "
                f"Diagnostic details: {self.get_dependency_error()}"
            )

        raw_model_id = kwargs.get("model_id") or kwargs.get("model_name") or kwargs.get("model")
        model_id = (
            str(raw_model_id)
            if raw_model_id and str(raw_model_id) not in ("None", "default", "")
            else self.default_model
        )
        precision = str(kwargs.get("precision", "fp32"))
        model = MODEL_MANAGER.get_cosyvoice(
            model_id,
            precision=precision,
            tts_models_path=self.models_path or None,
        )

        sample_rate: int = int(getattr(model, "sample_rate", 22050))
        reference_audio: str | None = kwargs.get("reference_audio", kwargs.get("ref_audio_path"))
        prompt_text: str | None = kwargs.get("prompt_text", kwargs.get("ref_text"))
        instruct_text: str | None = kwargs.get("instruct_text", kwargs.get("instruction"))

        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        generator: Generator[dict[str, Any], None, None] | None = None

        if reference_audio and os.path.exists(reference_audio):
            if instruct_text and len(instruct_text.strip()) > 0 and hasattr(model, "inference_instruct2"):
                generator = model.inference_instruct2(text, instruct_text.strip(), reference_audio, speed=speed)
            elif prompt_text and len(prompt_text.strip()) > 0:
                generator = model.inference_zero_shot(text, prompt_text.strip(), reference_audio, speed=speed)
            else:
                generator = model.inference_cross_lingual(text, reference_audio, speed=speed)
        elif instruct_text and len(instruct_text.strip()) > 0 and hasattr(model, "inference_instruct"):
            target_speaker = (
                voice if voice in self.get_voices() and voice not in ("cross_lingual", "zero_shot") else "中文女"
            )
            generator = model.inference_instruct(text, target_speaker, instruct_text.strip(), speed=speed)
        else:
            target_speaker = (
                voice if voice in self.get_voices() and voice not in ("cross_lingual", "zero_shot") else "中文女"
            )
            generator = model.inference_sft(text, target_speaker, speed=speed)

        if generator is None:
            raise RuntimeError("[TTSS CosyVoice] Inference failed to initialize generator.")

        speech_chunks: list[torch.Tensor] = []
        for output_dict in generator:
            if isinstance(output_dict, dict) and "tts_speech" in output_dict:
                chunk = output_dict["tts_speech"]
                if isinstance(chunk, torch.Tensor):
                    speech_chunks.append(chunk.cpu())
            elif isinstance(output_dict, torch.Tensor):
                speech_chunks.append(output_dict.cpu())

        if not speech_chunks:
            raise RuntimeError("[TTSS CosyVoice] Generated no audio frames.")

        final_speech = torch.cat(speech_chunks, dim=-1)
        if final_speech.ndim == 1:
            final_speech = final_speech.unsqueeze(0)

        max_val = torch.max(torch.abs(final_speech))
        if 0 < max_val < 0.1:
            final_speech = final_speech * (0.8 / max_val)

        import soundfile as sf

        sf.write(output_file, final_speech.squeeze(0).numpy(), sample_rate)
        return output_file

    def cleanup(self) -> None:
        """Unload model from VRAM when finished."""
        MODEL_MANAGER.unload_cosyvoice()
