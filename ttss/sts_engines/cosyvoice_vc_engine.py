"""
CosyVoice STS Engine - Zero-Shot Speech-to-Speech voice conversion adapter.
Uses dynamically discovered local CosyVoice 2 / 3 checkpoints without accidental re-downloads.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any

import torch

from ..constants import COSYVOICE_DEFAULT_MODELS
from ..manager import MODEL_MANAGER
from ..utils import discover_cosyvoice_models, get_engine_models_dir, load_audio_waveform, resolve_engine_import
from . import STSEngine


class CosyVoiceVCEngine(STSEngine):
    """Native Speech-to-Speech adapter using CosyVoice voice conversion."""

    name: str = "cosyvoice_vc"
    supports_zero_shot: bool = True
    supports_streaming: bool = False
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
        """Dynamically list local CosyVoice checkpoints first, then downloadable defaults."""
        discovered = list(discover_cosyvoice_models(self.models_path or None).keys())
        for name in COSYVOICE_DEFAULT_MODELS:
            if name not in discovered:
                discovered.append(name)
        return discovered

    def convert(
        self,
        source_audio: str,
        reference_audio: str,
        output_file: str,
        **kwargs: Any,
    ) -> str:
        """Perform zero-shot speech-to-speech voice conversion."""
        if not self.is_available():
            raise RuntimeError(
                "CosyVoice library is not available in environment or vendor fallbacks. "
                f"Diagnostic details: {self.get_dependency_error()}"
            )

        if not os.path.exists(source_audio):
            raise FileNotFoundError(f"Source audio file not found: {source_audio}")
        if not os.path.exists(reference_audio):
            raise FileNotFoundError(f"Reference audio file not found: {reference_audio}")

        raw_model = kwargs.get("model_id") or kwargs.get("model_name") or kwargs.get("model") or kwargs.get("preset")
        model_id = str(raw_model) if raw_model and str(raw_model) not in ("None", "default", "") else self.default_model
        precision = str(kwargs.get("precision", "fp32"))
        model = MODEL_MANAGER.get_cosyvoice(
            model_id,
            precision=precision,
            tts_models_path=self.models_path or None,
        )
        sample_rate: int = int(getattr(model, "sample_rate", 22050))
        speed: float = float(kwargs.get("speed", 1.0))

        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        src_tensor, _ = load_audio_waveform(source_audio, target_sr=16000, mono=True, return_numpy=False)
        ref_tensor, _ = load_audio_waveform(reference_audio, target_sr=16000, mono=True, return_numpy=False)

        if src_tensor.ndim > 1:
            src_tensor = src_tensor.squeeze(0)
        if ref_tensor.ndim > 1:
            ref_tensor = ref_tensor.squeeze(0)

        generator: Generator[dict[str, Any], None, None] = model.inference_vc(src_tensor, ref_tensor, speed=speed)

        speech_chunks: list[torch.Tensor] = []
        for output_dict in generator:
            if isinstance(output_dict, dict) and "tts_speech" in output_dict:
                chunk = output_dict["tts_speech"]
                if isinstance(chunk, torch.Tensor):
                    speech_chunks.append(chunk.cpu())
            elif isinstance(output_dict, torch.Tensor):
                speech_chunks.append(output_dict.cpu())

        if not speech_chunks:
            raise RuntimeError("[TTSS CosyVoice VC] Generated no output audio frames.")

        final_speech = torch.cat(speech_chunks, dim=-1)
        if final_speech.ndim == 1:
            final_speech = final_speech.unsqueeze(0)

        import soundfile as sf

        sf.write(output_file, final_speech.squeeze(0).numpy(), sample_rate)
        return output_file

    def cleanup(self) -> None:
        """Unload model from VRAM when finished."""
        MODEL_MANAGER.unload_cosyvoice()
