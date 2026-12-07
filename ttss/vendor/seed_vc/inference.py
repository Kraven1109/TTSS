"""
Seed-VC Native Inference Bridge for TTSS.
Provides cached convert_voice_zero_shot interface using vendor SeedVCWrapper without silent fake fallbacks.
"""

from __future__ import annotations

import os

import torch


def convert_voice_zero_shot(
    source_waveform: torch.Tensor,
    reference_waveform: torch.Tensor,
    sample_rate: int = 22050,
    preset_name: str = "whisper_small_wavenet",
    steps: int = 25,
    tts_models_path: str | None = None,
) -> tuple[torch.Tensor, int]:
    """Execute zero-shot voice conversion via cached Seed-VC DiT models."""
    if source_waveform.ndim == 1:
        source_waveform = source_waveform.unsqueeze(0)
    if reference_waveform.ndim == 1:
        reference_waveform = reference_waveform.unsqueeze(0)

    if not tts_models_path:
        from ttss.utils import get_paths

        _, _, tts_models_path, *_ = get_paths()

    seedvc_models_dir = os.path.join(tts_models_path, "Seed-VC")
    dit_path = os.path.join(seedvc_models_dir, "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
    if not os.path.exists(dit_path):
        raise FileNotFoundError(
            f"[TTSS Seed-VC] Required checkpoint not found at '{dit_path}'. "
            "Place Seed-VC weights inside ComfyUI/models/TTS/Seed-VC/."
        )

    from ttss.manager import MODEL_MANAGER

    wrapper = MODEL_MANAGER.get_seed_vc(tts_models_path=tts_models_path)
    use_f0 = "f0" in str(preset_name).lower() or "44k" in str(preset_name).lower()

    converted_audio = wrapper.convert_voice(
        source=source_waveform,
        target=reference_waveform,
        diffusion_steps=steps,
        f0_condition=use_f0,
    )
    if isinstance(converted_audio, tuple):
        converted_np, out_sr = converted_audio
        return torch.from_numpy(converted_np), int(out_sr)
    if isinstance(converted_audio, torch.Tensor):
        return converted_audio, int(sample_rate)
    raise RuntimeError(f"[TTSS Seed-VC] Unexpected return type from SeedVCWrapper: {type(converted_audio)}")
