"""Conditional reference audio preprocessing & peak headroom protection for ComfyUI-TTSS.

Ported from the empirically tuned ``ISSUE-0250`` audio preprocessor & ``audio_io.py``
peak-headroom helper in ``/DATA2/llm``:
- Fast 100ms-frame numpy acoustic profiler (``p10``, ``p50``, ``p90``, ``snr``, 15s-block ``spread``).
- Skips dynamic gain processing on already-clean, well-leveled reference voice samples so
  clean recordings are never over-processed or noise-gated.
- Engages ``highpass=f=80,lowpass=f=<band>,dynaudnorm=f=250:g=21:m=10:p=0.90:t=0.01``
  (via in-memory FFmpeg f32le pipe — zero temp files, original file untouched, never ``afftdn``)
  only when speech is quiet (``p90 < -20 dBFS``) or unevenly leveled (``spread >= 10 dB`` with
  ``min < -22 dBFS``).
- Preserves full vocal bandwidth for 48 kHz / 24 kHz voice cloning (``16 kHz`` lowpass when
  ``sr >= 32 kHz``, otherwise ``min(16000, sr * 0.45)``).
- Always applies ``apply_peak_headroom(ceiling=0.944, threshold=0.98)`` (~-0.5 dBFS) to prevent
  PCM hard-clipping without altering normal-level audio.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np

HIGHPASS_HZ = 80
DYNAUDNORM_SPEC = "dynaudnorm=f=250:g=21:m=10:p=0.90:t=0.01:b=1"

# Conditional trigger thresholds (dBFS on 100ms frame RMS — ISSUE-0250)
QUIET_SPEECH_P90_DB = -20.0
IMBALANCE_SPREAD_DB = 10.0
IMBALANCE_MIN_BLOCK_P90_DB = -22.0
SILENCE_BLOCK_FLOOR_DB = -55.0
NEAR_SILENT_CLIP_P90_DB = -65.0


@dataclass(frozen=True)
class AudioProfile:
    """Fast 100ms-frame acoustic profile computed purely in numpy."""

    duration_s: float
    p10_db: float
    p50_db: float
    p90_db: float
    snr_db: float
    block_p90_min_db: float
    block_p90_max_db: float
    block_spread_db: float


@dataclass(frozen=True)
class PreprocessDecision:
    """Decision on whether to apply dynamic loudness normalization to a reference sample."""

    should_normalize: bool
    reason: str
    profile: AudioProfile


def apply_peak_headroom(
    waveform: np.ndarray,
    ceiling: float = 0.944,
    threshold: float = 0.98,
) -> np.ndarray:
    """Scale peaks above ``threshold`` down to ``ceiling`` (~-0.5 dBFS) to prevent PCM clipping."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak > threshold:
        arr = arr * (ceiling / peak)
    return arr


def analyze_audio_profile(pcm: np.ndarray, *, sampling_rate: int = 16000) -> AudioProfile:
    """Measure loudness percentiles and multi-block spread in <5 ms using numpy."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        # Downmix to mono for loudness profiling
        arr = np.mean(arr, axis=0) if arr.shape[0] < arr.shape[-1] else np.mean(arr, axis=-1)
    arr = arr.reshape(-1)

    n_samples = int(arr.size)
    if n_samples == 0 or sampling_rate <= 0:
        return AudioProfile(0.0, -120.0, -120.0, -120.0, 0.0, -120.0, -120.0, 0.0)

    duration_s = n_samples / float(sampling_rate)
    win = max(1, int(0.1 * sampling_rate))
    n_frames = n_samples // win
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        db_val = float(20.0 * np.log10(rms))
        return AudioProfile(duration_s, db_val, db_val, db_val, 0.0, db_val, db_val, 0.0)

    frames = arr[: n_frames * win].reshape(n_frames, win)
    rms_frames = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db_frames = 20.0 * np.log10(rms_frames)
    p10, p50, p90 = [float(x) for x in np.percentile(db_frames, [10, 50, 90])]
    snr = max(0.0, p90 - p10)

    # 15-second blocks (150 x 100ms frames) to detect level imbalance across a clip
    block_frames = 150
    min_block_frames = 30
    active_block_p90s: list[float] = []
    for start in range(0, n_frames, block_frames):
        blk = db_frames[start : start + block_frames]
        if blk.size < min_block_frames:
            continue
        bp90 = float(np.percentile(blk, 90))
        if bp90 >= SILENCE_BLOCK_FLOOR_DB:
            active_block_p90s.append(bp90)

    if len(active_block_p90s) >= 2:
        bmin = min(active_block_p90s)
        bmax = max(active_block_p90s)
        spread = bmax - bmin
    else:
        bmin = p90
        bmax = p90
        spread = 0.0

    return AudioProfile(
        duration_s=round(duration_s, 2),
        p10_db=round(p10, 1),
        p50_db=round(p50, 1),
        p90_db=round(p90, 1),
        snr_db=round(snr, 1),
        block_p90_min_db=round(bmin, 1),
        block_p90_max_db=round(bmax, 1),
        block_spread_db=round(spread, 1),
    )


def decide_preprocessing(profile: AudioProfile, *, mode: str = "auto") -> PreprocessDecision:
    """Decide whether to engage conditional ``dynaudnorm`` loudness leveling."""
    eff_mode = (mode or "auto").strip().lower()
    if eff_mode in ("off", "false", "0", "none"):
        return PreprocessDecision(False, "disabled", profile)
    if eff_mode in ("always", "on", "true", "1"):
        return PreprocessDecision(True, "forced", profile)
    if profile.duration_s < 0.5 or profile.p90_db < NEAR_SILENT_CLIP_P90_DB:
        return PreprocessDecision(False, "near-silent", profile)

    # Guard against loud uniform music/audio
    if profile.p90_db >= -16.0 and profile.block_spread_db < 6.0 and profile.snr_db < 10.0:
        return PreprocessDecision(False, "loud-uniform", profile)

    if profile.p90_db < QUIET_SPEECH_P90_DB:
        return PreprocessDecision(True, f"quiet speech p90={profile.p90_db:.1f} dBFS", profile)

    if profile.block_spread_db >= IMBALANCE_SPREAD_DB and profile.block_p90_min_db < IMBALANCE_MIN_BLOCK_P90_DB:
        return PreprocessDecision(
            True,
            f"uneven levels spread={profile.block_spread_db:.1f} dB (min={profile.block_p90_min_db:.1f} dBFS)",
            profile,
        )

    return PreprocessDecision(False, "clean-normal", profile)


def _run_ffmpeg_pipe_filter(
    pcm_ch_first: np.ndarray,
    sample_rate: int,
    af_chain: str,
) -> np.ndarray | None:
    """Run an FFmpeg ``-af`` filter in-memory over float32 PCM (zero temp files)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    channels, _ = pcm_ch_first.shape
    interleaved = np.ascontiguousarray(pcm_ch_first.T, dtype="<f4")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-af",
        af_chain,
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "pipe:1",
    ]
    try:
        res = subprocess.run(
            cmd,
            input=interleaved.tobytes(),
            capture_output=True,
            timeout=60,
            check=False,
        )
        if res.returncode != 0 or not res.stdout:
            return None
        out = np.frombuffer(res.stdout, dtype="<f4").copy()
        usable = (out.size // channels) * channels
        if usable == 0:
            return None
        return out[:usable].reshape(-1, channels).T
    except Exception:
        return None


def preprocess_reference_waveform(
    waveform: Any,
    sample_rate: int,
    *,
    mode: str = "auto",
) -> tuple[Any, PreprocessDecision]:
    """Conditionally normalize reference voice audio (ISSUE-0250) + protect peak headroom.

    Accepts a PyTorch tensor of shape ``[channels, samples]`` or ``[batch, channels, samples]``.
    Never mutates disk files. Clean, well-leveled samples skip ``dynaudnorm`` and only receive
    80 Hz sub-bass rumble filtering + -0.5 dBFS peak headroom protection.
    """
    import torch

    orig_device = waveform.device
    orig_shape = waveform.shape
    wf_2d = waveform.clone().detach().float()
    while wf_2d.ndim > 2:
        wf_2d = wf_2d.squeeze(0)
    if wf_2d.ndim == 1:
        wf_2d = wf_2d.unsqueeze(0)

    w_np = wf_2d.cpu().numpy().astype(np.float32, copy=False)
    profile = analyze_audio_profile(w_np, sampling_rate=sample_rate)
    decision = decide_preprocessing(profile, mode=mode)

    lowpass_hz = min(16000, int(sample_rate * 0.45))
    if decision.should_normalize:
        af = f"highpass=f={HIGHPASS_HZ},lowpass=f={lowpass_hz},{DYNAUDNORM_SPEC}"
        filtered = _run_ffmpeg_pipe_filter(w_np, sample_rate, af)
        if filtered is not None:
            w_np = filtered
        else:
            # Safe fallback if ffmpeg binary is missing: peak normalize to -1.0 dBFS
            peak = float(np.max(np.abs(w_np)))
            if peak > 1e-6:
                w_np = w_np * (10 ** (-1.0 / 20.0) / peak)
    else:
        # Clean-normal sample: gentle 80 Hz rumble filter only (no noise-gate / dynaudnorm)
        try:
            import torchaudio.functional as F_ta

            t_clean = F_ta.highpass_biquad(torch.from_numpy(w_np), sample_rate, cutoff_freq=float(HIGHPASS_HZ))
            w_np = t_clean.numpy()
        except Exception:
            pass

    w_np = apply_peak_headroom(w_np, ceiling=0.944, threshold=0.98)
    out_tensor = torch.from_numpy(w_np).to(orig_device).float()
    if out_tensor.shape[-1] == orig_shape[-1]:
        out_tensor = out_tensor.view(orig_shape)
    return out_tensor, decision
