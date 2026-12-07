"""
Seed-VC STS Engine Adapter - Zero-shot Speech-to-Speech Voice Conversion.
Supports presets: 'whisper_small_wavenet', 'xlsr_tiny', and 'whisper_base_f0_44k'.
"""

from __future__ import annotations

import os
from typing import Any

from ..constants import SEED_VC_PRESETS
from ..manager import MODEL_MANAGER
from ..utils import get_engine_models_dir, load_audio_waveform, resolve_engine_import
from . import STSEngine


class SeedVCEngine(STSEngine):
    """Native Seed-VC Speech-to-Speech voice conversion adapter."""

    name: str = "seed_vc"
    supports_zero_shot: bool = True
    supports_streaming: bool = True
    requires_gpu: bool = True

    def __init__(self, models_path: str = "") -> None:
        self.models_path: str = models_path
        self.default_preset: str = "whisper_small_wavenet"
        if models_path:
            os.makedirs(os.path.join(models_path, "Seed-VC"), exist_ok=True)
        else:
            get_engine_models_dir("Seed-VC")

    def is_available(self) -> bool:
        """Check if seed_vc vendored module or external package is available."""
        return resolve_engine_import("seed_vc", ["Seed-VC", "ComfyUI-Seed-VC"], engine_key=self.name)

    def get_models(self) -> list[str]:
        """Return available Seed-VC presets."""
        return list(SEED_VC_PRESETS)

    def convert(
        self,
        source_audio: str,
        reference_audio: str,
        output_file: str,
        **kwargs: Any,
    ) -> str:
        """Convert timbre of source_audio to reference_audio using Seed-VC zero-shot DiT."""
        if not self.is_available():
            raise RuntimeError(
                "Seed-VC library or model directory is not available in environment. "
                f"Diagnostic details: {self.get_dependency_error()}"
            )

        preset: str = str(kwargs.get("preset") or kwargs.get("model") or self.default_preset)
        diffusion_steps: int = int(kwargs.get("diffusion_steps", 25))

        src_tensor, src_sr = load_audio_waveform(source_audio, target_sr=22050, mono=True, return_numpy=False)
        ref_tensor, _ = load_audio_waveform(reference_audio, target_sr=22050, mono=True, return_numpy=False)

        from ttss.vendor.seed_vc import inference as svc_inf

        converted_tensor, out_sr = svc_inf.convert_voice_zero_shot(
            source_waveform=src_tensor,
            reference_waveform=ref_tensor,
            sample_rate=src_sr,
            preset_name=preset,
            steps=diffusion_steps,
            tts_models_path=self.models_path or None,
        )

        if converted_tensor.ndim == 1:
            converted_tensor = converted_tensor.unsqueeze(0)

        import soundfile as sf

        out_arr = converted_tensor.cpu().numpy()
        if out_arr.ndim > 1:
            out_arr = out_arr.T
        sf.write(output_file, out_arr, out_sr)
        return output_file

    def cleanup(self) -> None:
        """Release VRAM occupied by Seed-VC models."""
        MODEL_MANAGER.unload_seed_vc()
