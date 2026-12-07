"""
Seed-VC STS Engine Adapter - Zero-shot Speech-to-Speech Voice Conversion (v2 SoTA & v1 Classic).
Default preset: 'seed_vc_v2 (SoTA Timbre)' using ASTRAL-Quantization + CFM + AR.
"""

from __future__ import annotations

import os
from typing import Any

from ..constants import SEED_VC_PRESETS
from ..manager import MODEL_MANAGER
from ..utils import get_engine_models_dir, resolve_engine_import
from . import STSEngine


class SeedVCEngine(STSEngine):
    """Native Seed-VC Speech-to-Speech voice conversion adapter."""

    name: str = "seed_vc"
    supports_zero_shot: bool = True
    supports_streaming: bool = True
    requires_gpu: bool = True

    def __init__(self, models_path: str = "") -> None:
        self.models_path: str = models_path
        self.default_preset: str = SEED_VC_PRESETS[0]
        if models_path:
            os.makedirs(os.path.join(models_path, "Seed-VC"), exist_ok=True)
        else:
            get_engine_models_dir("Seed-VC")

    def is_available(self) -> bool:
        """Check if seed_vc vendored module is available."""
        return resolve_engine_import("seed_vc", ["Seed-VC", "ComfyUI-Seed-VC"], engine_key=self.name)

    def get_models(self) -> list[str]:
        """Return available Seed-VC presets (v2 SoTA first, v1 fallback)."""
        return list(SEED_VC_PRESETS)

    def convert(
        self,
        source_audio: str,
        reference_audio: str,
        output_file: str,
        **kwargs: Any,
    ) -> str:
        """Convert timbre (and optionally style/accent) of source_audio to reference_audio."""
        if not self.is_available():
            raise RuntimeError(
                "Seed-VC library or model directory is not available in environment. "
                f"Diagnostic details: {self.get_dependency_error()}"
            )

        preset: str = str(kwargs.get("preset") or kwargs.get("model") or self.default_preset)
        diffusion_steps: int = int(kwargs.get("diffusion_steps", 30))
        speed: float = float(kwargs.get("speed", 1.0))

        from ttss.vendor.seed_vc import inference as svc_inf

        converted_tensor, out_sr = svc_inf.convert_voice_zero_shot(
            preset_name=preset,
            steps=diffusion_steps,
            tts_models_path=self.models_path or None,
            source_audio_path=source_audio,
            reference_audio_path=reference_audio,
            speed=speed,
        )

        if converted_tensor.ndim == 1:
            converted_tensor = converted_tensor.unsqueeze(0)

        import numpy as np
        import soundfile as sf

        out_arr = converted_tensor.cpu().float().numpy()
        peak = float(np.max(np.abs(out_arr))) if out_arr.size else 0.0
        if peak > 0.98:
            # Prevent PCM hard-clipping from BigVGAN overshoot (-0.5 dBFS headroom)
            out_arr = out_arr * (0.944 / peak)
        if out_arr.ndim > 1:
            out_arr = out_arr.T
        sf.write(output_file, out_arr, out_sr)
        return output_file

    def cleanup(self) -> None:
        """Release VRAM occupied by Seed-VC models."""
        MODEL_MANAGER.unload_seed_vc()
