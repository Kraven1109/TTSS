"""
Seed-VC Native Inference Bridge for TTSS.
Supports Seed-VC v2 (2026 SoTA ASTRAL + CFM + AR with optional style/accent conversion)
and Seed-VC v1 (Whisper-small + BigVGAN 22kHz fallback).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch


def _run_v2_full(
    wrapper: Any,
    source_audio_path: str,
    reference_audio_path: str,
    diffusion_steps: int,
    length_adjust: float,
    convert_style: bool,
) -> tuple[torch.Tensor, int]:
    """Execute Seed-VC v2 chunked conversion cleanly (handles arbitrary long audio)."""
    dev = next(wrapper.parameters()).device
    dtype = torch.float16 if dev.type == "cuda" else torch.float32

    gen = wrapper.convert_voice_with_streaming(
        source_audio_path=source_audio_path,
        target_audio_path=reference_audio_path,
        diffusion_steps=diffusion_steps,
        length_adjust=length_adjust,
        intelligebility_cfg_rate=0.7,
        similarity_cfg_rate=0.7,
        convert_style=convert_style,
        anonymization_only=False,
        device=dev,
        dtype=dtype,
        stream_output=False,
    )

    full_audio: np.ndarray | None = None
    try:
        while True:
            item = next(gen)
            if isinstance(item, tuple) and len(item) == 2 and item[1] is not None:
                _, full_audio = item
    except StopIteration as stop:
        if stop.value is not None:
            full_audio = stop.value

    if full_audio is None:
        raise RuntimeError("[TTSS Seed-VC v2] Generator returned no audio output.")

    wav_np = np.asarray(full_audio, dtype=np.float32)
    if wav_np.ndim == 1:
        wav_np = wav_np[np.newaxis, :]
    return torch.from_numpy(wav_np), int(getattr(wrapper, "sr", 22050))


def convert_voice_zero_shot(
    source_waveform: torch.Tensor | None = None,
    reference_waveform: torch.Tensor | None = None,
    sample_rate: int = 22050,
    preset_name: str = "seed_vc_v2 (SoTA Timbre)",
    steps: int = 30,
    tts_models_path: str | None = None,
    source_audio_path: str | None = None,
    reference_audio_path: str | None = None,
    speed: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Execute zero-shot voice conversion via Seed-VC v2 (default) or v1."""
    if not tts_models_path:
        from ttss.utils import get_paths

        _, _, tts_models_path, *_ = get_paths()

    seedvc_models_dir = os.path.join(tts_models_path, "Seed-VC")
    preset_lower = str(preset_name).lower()
    use_v1 = "v1" in preset_lower or "whisper" in preset_lower or "xlsr" in preset_lower

    from ttss.manager import MODEL_MANAGER

    # Seed-VC v2 (SoTA 2026: ASTRAL-Quantization + CFM + AR)
    if not use_v1:
        cfm_path = os.path.join(seedvc_models_dir, "v2", "cfm_small.pth")
        ar_path = os.path.join(seedvc_models_dir, "v2", "ar_base.pth")
        if not (os.path.isfile(cfm_path) and os.path.isfile(ar_path)):
            raise FileNotFoundError(
                f"[TTSS Seed-VC v2] Required v2 checkpoints not found under '{os.path.join(seedvc_models_dir, 'v2')}'. "
                "Expected cfm_small.pth and ar_base.pth."
            )
        if not (source_audio_path and os.path.isfile(source_audio_path)):
            raise FileNotFoundError(f"[TTSS Seed-VC v2] source_audio_path not found: {source_audio_path}")
        if not (reference_audio_path and os.path.isfile(reference_audio_path)):
            raise FileNotFoundError(f"[TTSS Seed-VC v2] reference_audio_path not found: {reference_audio_path}")

        wrapper_v2 = MODEL_MANAGER.get_seed_vc_v2(tts_models_path=tts_models_path)
        convert_style = "style" in preset_lower
        length_adjust = 1.0 / max(0.5, min(2.0, float(speed)))
        return _run_v2_full(
            wrapper=wrapper_v2,
            source_audio_path=source_audio_path,
            reference_audio_path=reference_audio_path,
            diffusion_steps=int(steps),
            length_adjust=length_adjust,
            convert_style=convert_style,
        )

    # Seed-VC v1 classic fallback (Whisper-small + BigVGAN 22kHz)
    dit_path = os.path.join(seedvc_models_dir, "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
    if not os.path.isfile(dit_path):
        raise FileNotFoundError(
            f"[TTSS Seed-VC v1] Required checkpoint not found at '{dit_path}'."
        )

    if source_waveform is None or reference_waveform is None:
        from ttss.utils import load_audio_waveform

        assert source_audio_path and reference_audio_path
        source_waveform, sample_rate = load_audio_waveform(source_audio_path, target_sr=22050, mono=True, return_numpy=False)
        reference_waveform, _ = load_audio_waveform(reference_audio_path, target_sr=22050, mono=True, return_numpy=False)

    if source_waveform.ndim == 1:
        source_waveform = source_waveform.unsqueeze(0)
    if reference_waveform.ndim == 1:
        reference_waveform = reference_waveform.unsqueeze(0)

    wrapper_v1 = MODEL_MANAGER.get_seed_vc(tts_models_path=tts_models_path)
    converted_audio = wrapper_v1.convert_voice(
        source=source_waveform,
        target=reference_waveform,
        diffusion_steps=int(steps),
        f0_condition=False,
    )
    if isinstance(converted_audio, tuple):
        converted_np, out_sr = converted_audio
        return torch.from_numpy(converted_np), int(out_sr)
    if isinstance(converted_audio, torch.Tensor):
        return converted_audio, int(sample_rate)
    raise RuntimeError(f"[TTSS Seed-VC v1] Unexpected return type: {type(converted_audio)}")
