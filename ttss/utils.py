"""
TTSS Utilities - Common helper functions.
"""

import os
import re
from pathlib import Path
from typing import Any, Literal, overload

import torch


# =============================================================================
# Path Utilities
# =============================================================================
def get_paths() -> tuple[str, str, str, str, str, str, str, str]:
    """Get all TTSS-related paths.

    Returns:
        Tuple of (input_path, output_path, tts_models_path,
                  tts_reference_path, tts_voices_path,
                  tts_orpheus_path, tts_csm_path, tts_qwen3_path)
    """
    folder_paths: Any = None
    try:
        import folder_paths as _fp

        folder_paths = _fp
    except ImportError:
        folder_paths = None

    now_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if folder_paths is not None:
        input_path = folder_paths.get_input_directory()
        output_path = folder_paths.get_output_directory()
        tts_models_path = os.path.join(folder_paths.models_dir, "TTS")
    else:
        input_path = os.path.join(now_dir, "_scratch", "fallback_input")
        output_path = os.path.join(now_dir, "_scratch", "fallback_output")

        # Check environment variables for portable testing without hardcoding paths
        models_root = None
        if os.environ.get("COMFYUI_MODELS_DIR") and os.path.exists(os.environ.get("COMFYUI_MODELS_DIR", "")):
            env_models = os.environ.get("COMFYUI_MODELS_DIR", "").rstrip("/\\")
            if os.path.basename(env_models).lower() == "tts":
                models_root = os.path.dirname(env_models)
            else:
                models_root = env_models
        elif os.environ.get("COMFYUI_PATH") and os.path.exists(
            os.path.join(os.environ.get("COMFYUI_PATH", ""), "models")
        ):
            models_root = os.path.join(os.environ.get("COMFYUI_PATH", ""), "models")
        elif os.environ.get("COMFYUI_CUSTOM_NODES"):
            p_models = os.path.join(os.path.dirname(os.environ.get("COMFYUI_CUSTOM_NODES", "")), "models")
            if os.path.exists(p_models):
                models_root = p_models

        if not models_root:
            # Check relative parent (standard when deployed inside ComfyUI/custom_nodes/comfyUI-TTSS)
            p_models = os.path.abspath(os.path.join(now_dir, "..", "..", "models"))
            if os.path.exists(p_models):
                models_root = p_models
            else:
                models_root = os.path.join(now_dir, "_scratch", "fallback_models")

        tts_models_path = os.path.join(models_root, "TTS")

    # Keep 8-tuple return shape for backward compatibility with existing callers
    tts_reference_path = ""
    tts_voices_path = ""
    tts_unused_1 = ""
    tts_unused_2 = ""
    tts_unused_3 = ""

    for path in [output_path, tts_models_path]:
        os.makedirs(path, exist_ok=True)

    return (
        input_path,
        output_path,
        tts_models_path,
        tts_reference_path,
        tts_voices_path,
        tts_unused_1,
        tts_unused_2,
        tts_unused_3,
    )


def discover_cosyvoice_models(tts_models_path: str | None = None) -> dict[str, str]:
    """Dynamically discover valid local CosyVoice 2/3 checkpoint directories.

    Scans both ``models/TTS/CosyVoice/*`` and sibling ``models/cosyVoice/*`` so unified
    or external CosyVoice checkpoints are found without redundant downloads.
    """
    if not tts_models_path:
        _, _, tts_models_path, *_ = get_paths()

    models_root = os.path.dirname(os.path.abspath(tts_models_path))
    candidate_roots = [
        os.path.join(tts_models_path, "CosyVoice"),
        os.path.join(tts_models_path, "cosyvoice"),
        os.path.join(models_root, "cosyVoice"),
        os.path.join(models_root, "CosyVoice"),
    ]

    found: dict[str, str] = {}
    seen_real: set[str] = set()

    def _is_valid_ckpt(dir_path: str) -> bool:
        has_yaml = any(
            os.path.isfile(os.path.join(dir_path, cfg))
            for cfg in ("cosyvoice3.yaml", "cosyvoice2.yaml", "cosyvoice.yaml")
        )
        has_weights = any(
            os.path.isfile(os.path.join(dir_path, w)) for w in ("llm.pt", "llm.rl.pt", "flow.pt", "model.safetensors")
        )
        return has_yaml and has_weights

    for root in candidate_roots:
        if not os.path.isdir(root):
            continue
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for entry in entries:
            full_path = os.path.join(root, entry)
            if not os.path.isdir(full_path):
                continue
            real_path = os.path.realpath(full_path)
            if real_path in seen_real:
                continue
            if _is_valid_ckpt(full_path):
                seen_real.add(real_path)
                found.setdefault(entry, full_path)

    # Sort newest generation (CosyVoice3) first
    ordered = dict(
        sorted(
            found.items(),
            key=lambda kv: (0 if "3" in kv[0] else (1 if "2" in kv[0] else 2), kv[0].lower()),
        )
    )
    return ordered


def get_engine_models_dir(engine_name: str) -> str:
    """Resolve and ensure target directory for a specific TTS/STS engine model inside ComfyUI models/TTS/.

    Args:
        engine_name: Name of engine (e.g., 'CosyVoice', 'Seed-VC', 'FishSpeech', 'IndexTTS2').

    Returns:
        Absolute path to the engine model directory.
    """
    _, _, tts_models_path, _, _, _, _, _ = get_paths()
    engine_dir = os.path.join(tts_models_path, engine_name)
    os.makedirs(engine_dir, exist_ok=True)
    return engine_dir


# =============================================================================
# Text Processing
# =============================================================================
def sanitize_text(text: str, engine: str) -> str:
    """Sanitize text based on engine requirements."""
    if not text:
        return ""

    # Normalize whitespace
    text = " ".join(text.split())

    if engine == "edge-tts":
        text = strip_emotion_tags(text)
        text = text.replace('"', "").replace("'", "").replace("\n", " ")
        return text.strip()

    if engine == "kokoro":
        return strip_emotion_tags(text).strip()

    return text.strip()


def strip_emotion_tags(text: str) -> str:
    """Remove Orpheus-style emotion tags like <laugh>, <sigh>, etc."""
    cleaned = re.sub(r"<[a-zA-Z_]+>", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def smart_split_text(text: str, max_chars: int = 800) -> list[str]:
    """Smart text splitting with semantic awareness.

    Features:
    - Semantic sentence boundary detection
    - Dialogue-aware splitting
    - Abbreviation protection
    """
    if len(text) <= max_chars:
        return [text]

    # Protect abbreviations
    protected_text = text
    abbreviations = [
        "etc.",
        "i.e.",
        "e.g.",
        "vs.",
        "U.S.",
        "U.K.",
        "Dr.",
        "Mr.",
        "Mrs.",
        "Ms.",
        "Prof.",
        "Sr.",
        "Jr.",
        "Ph.D.",
        "M.D.",
        "Inc.",
        "Ltd.",
    ]
    for abbr in abbreviations:
        protected_text = protected_text.replace(abbr, abbr.replace(".", "|"))

    # Split by sentence endings
    sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z"\'\[])'
    raw_chunks = re.split(sentence_pattern, protected_text.strip())

    # Restore abbreviations and clean up
    cleaned = []
    for chunk in raw_chunks:
        if chunk.strip():
            chunk = chunk.replace("|", ".")
            cleaned.append(chunk.strip())

    # Group into appropriately sized chunks
    final_chunks: list[str] = []
    current = ""

    for sentence in cleaned:
        if len(current + sentence + " ") < max_chars:
            current += sentence + " "
        else:
            if current.strip():
                final_chunks.append(current.strip())

            # Handle long sentences
            if len(sentence) >= max_chars:
                sub_chunks = _split_long_sentence(sentence, max_chars)
                final_chunks.extend(sub_chunks)
                current = ""
            else:
                current = sentence + " "

    if current.strip():
        final_chunks.append(current.strip())

    return final_chunks if final_chunks else [text]


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split long sentences by clauses and phrases."""
    chunks = []
    parts = re.split(r"([,;:])\s+", sentence)
    current = ""

    for part in parts:
        if len(current + part) < max_chars:
            current += part
        else:
            if current.strip():
                chunks.append(current.strip())
            current = part

    if current.strip():
        chunks.append(current.strip())

    return chunks


# =============================================================================
# Universal Audio Loading & Processing
# =============================================================================
def load_audio_waveform(
    file_path: str, target_sr: int | None = None, mono: bool = True, return_numpy: bool = False
) -> tuple[Any, int]:
    """Load audio file (.m4a, .wav, .mp3, .flac) directly into memory using PyAV or soundfile without temporary files.

    Args:
        file_path: Absolute path to audio file.
        target_sr: Optional target sample rate to resample to.
        mono: If True, average channels to single mono channel.
        return_numpy: If True, return 1D or 2D numpy array instead of PyTorch Tensor.

    Returns:
        Tuple of (waveform, sample_rate) where waveform is tensor of shape [channels, samples] or numpy array.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    import numpy as np
    import torch

    waveform_np: np.ndarray | None = None
    orig_sr: int = 24000
    e_sf: Exception | None = None
    e_av: Exception | None = None

    # Primary loader for WAV/FLAC/OGG: soundfile (preserves exact stereo channels without PyAV packed-interleave bug)
    try:
        import soundfile as sf

        data, orig_sr = sf.read(file_path, dtype="float32", always_2d=True)
        waveform_np = data.T  # [channels, samples]
    except Exception as exc_sf:
        e_sf = exc_sf

    # Fallback loader for compressed formats (.m4a, .aac, .mp3): PyAV with proper packed stereo de-interleaving
    if waveform_np is None:
        try:
            import av

            container = av.open(file_path)
            frames = []
            stream = container.streams.audio[0]
            orig_sr = stream.rate
            num_ch = int(getattr(stream, "channels", 1) or 1)
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                if arr.dtype == np.int16:
                    arr = arr.astype(np.float32) / 32768.0
                elif arr.dtype == np.int32:
                    arr = arr.astype(np.float32) / 2147483648.0
                elif arr.dtype != np.float32:
                    arr = arr.astype(np.float32)
                if frame.format.is_packed and num_ch > 1:
                    arr = arr.reshape(-1, num_ch).T  # [channels, samples]
                elif arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                frames.append(arr)
            if frames:
                waveform_np = np.concatenate(frames, axis=-1)
        except Exception as exc_av:
            e_av = exc_av

    if waveform_np is None:
        raise RuntimeError(f"Failed to load audio {file_path}. Soundfile error: {e_sf}; PyAV error: {e_av}")

    # Handle mono channel conversion
    if mono and waveform_np.shape[0] > 1:
        waveform_np = np.mean(waveform_np, axis=0, keepdims=True)

    waveform_tensor = torch.from_numpy(waveform_np).float()

    # Resample if target sample rate differs from source
    if target_sr is not None and target_sr != orig_sr:
        try:
            import torchaudio.transforms as T

            resampler = T.Resample(orig_freq=orig_sr, new_freq=target_sr)
            waveform_tensor = resampler(waveform_tensor)
            orig_sr = target_sr
        except ImportError:
            try:
                import librosa

                w_np = librosa.resample(waveform_tensor.numpy(), orig_sr=orig_sr, target_sr=target_sr)
                waveform_tensor = torch.from_numpy(w_np).float()
                orig_sr = target_sr
            except Exception as e_resamp:
                print(f"[!] Warning: Could not resample audio from {orig_sr} to {target_sr}: {e_resamp}")

    if return_numpy:
        return waveform_tensor.squeeze().numpy(), orig_sr
    return waveform_tensor, orig_sr


def enhance_audio_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    highpass_freq: float = 80.0,
    lowpass_freq: float = 14000.0,
    denoise_strength: float = 0.95,
    target_dbfs: float = -1.0,
) -> torch.Tensor:
    """Enhance speech audio using multi-stage DSP (bandpass, spectral denoising, noise gating, and normalization).

    Args:
        waveform: Input audio tensor with shape [channels, samples] or [batch, channels, samples].
        sample_rate: Audio sample rate in Hz.
        highpass_freq: Cutoff frequency for low-end rumble removal.
        lowpass_freq: Cutoff frequency for high-end digital hiss removal.
        denoise_strength: Proportion of estimated noise profile to subtract (0.0 to 1.0).
        target_dbfs: Target peak amplitude normalization in dBFS (e.g. -1.0).

    Returns:
        Enhanced audio waveform tensor matching original shape and device.
    """
    import math

    import numpy as np

    orig_device = waveform.device
    orig_shape = waveform.shape
    wf_2d = waveform.clone().detach().float()
    while wf_2d.ndim > 2:
        wf_2d = wf_2d.squeeze(0)
    if wf_2d.ndim == 1:
        wf_2d = wf_2d.unsqueeze(0)

    # 1. Bandpass filtering via torchaudio functional
    try:
        import torchaudio.functional as F_ta

        if highpass_freq > 0:
            wf_2d = F_ta.highpass_biquad(wf_2d, sample_rate, cutoff_freq=float(highpass_freq))
            wf_2d = F_ta.highpass_biquad(wf_2d, sample_rate, cutoff_freq=float(highpass_freq))
        if lowpass_freq < (sample_rate / 2.0) and lowpass_freq > 0:
            wf_2d = F_ta.lowpass_biquad(wf_2d, sample_rate, cutoff_freq=float(lowpass_freq))
    except Exception as e:
        print(f"[TTSS] Note: Torchaudio biquad filtering unavailable or failed: {e}")

    # Convert to numpy for spectral subtract & gate
    w_np = wf_2d.cpu().numpy()

    # 2. Spectral subtraction via noisereduce
    if denoise_strength > 0.0:
        try:
            import noisereduce as nr

            w_np = nr.reduce_noise(
                y=w_np,
                sr=sample_rate,
                stationary=True,
                prop_decrease=float(denoise_strength),
                n_fft=2048 if sample_rate >= 32000 else 1024,
                win_length=2048 if sample_rate >= 32000 else 1024,
                hop_length=512 if sample_rate >= 32000 else 256,
                freq_mask_smooth_hz=500,
                time_mask_smooth_ms=60,
            )
        except Exception as e_nr:
            print(f"[TTSS] Note: noisereduce spectral filtering unavailable or failed: {e_nr}")

    # 3. Downward expander / soft noise gate for silent pauses
    for ch in range(w_np.shape[0]):
        ch_data = w_np[ch]
        win_size = max(1, int(sample_rate * 0.05))
        pad_size = win_size // 2
        kernel = np.ones(win_size) / win_size
        sq_sig = np.pad(ch_data**2, (pad_size, max(0, win_size - 1 - pad_size)), mode="reflect")
        env_rms = np.sqrt(np.convolve(sq_sig, kernel, mode="valid")[: len(ch_data)])
        thresh = np.max(np.abs(ch_data)) * (10 ** (-42.0 / 20.0))
        gain = np.where(env_rms > thresh, 1.0, 0.125 + 0.875 * (env_rms / (thresh + 1e-8)))
        w_np[ch] = ch_data * gain

    # 4. Peak Loudness Normalization
    if target_dbfs <= 0.0:
        target_peak = 10 ** (float(target_dbfs) / 20.0)
        cur_peak = np.abs(w_np).max()
        if cur_peak > 0:
            w_np = w_np * (target_peak / cur_peak)

    enhanced_tensor = torch.from_numpy(w_np).to(orig_device).float()
    return enhanced_tensor.view(orig_shape)


_ENGINE_IMPORT_ERRORS: dict[str, str] = {}


def record_engine_import_error(package_name: str, error_msg: str, engine_key: str | None = None) -> None:
    """Record an engine dependency failure into the diagnostic registry."""
    _ENGINE_IMPORT_ERRORS[package_name] = error_msg
    if engine_key and engine_key != package_name:
        _ENGINE_IMPORT_ERRORS[engine_key] = error_msg


def get_engine_import_error(package_name: str) -> str | None:
    """Retrieve the recorded diagnostic import failure message for a module or engine."""
    return _ENGINE_IMPORT_ERRORS.get(package_name)


def resolve_engine_import(
    package_name: str,
    fallback_names: list[str] | None = None,
    engine_key: str | None = None,
) -> bool:
    """Resolve and import an engine package, checking internal vendor directory, relative custom_nodes, and models directories without hardcoded paths.

    Args:
        package_name: Name of module to import (e.g. 'cosyvoice.cli.cosyvoice').
        fallback_names: Optional list of folder basenames to search in parent custom_nodes or models/TTS.
        engine_key: Optional engine identifier to bind errors to.

    Returns:
        True if import succeeded, False otherwise.
    """
    import os
    import sys

    now_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vendor_dir = os.path.join(now_dir, "ttss", "vendor")
    if os.path.exists(vendor_dir) and vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)

    try:
        __import__(package_name)
        _ENGINE_IMPORT_ERRORS.pop(package_name, None)
        if engine_key:
            _ENGINE_IMPORT_ERRORS.pop(engine_key, None)
        return True
    except ImportError as e:
        # Save Primary Reported Error from the original import attempt
        record_engine_import_error(package_name, f"ImportError: {e!s}", engine_key=engine_key)
        if not fallback_names:
            return False

        # Gather candidate parent directories where fallback packages/custom nodes might exist
        candidate_parents = [os.path.abspath(os.path.join(now_dir, ".."))]

        # 1. Try ComfyUI native folder_paths runtime module if available
        try:
            import folder_paths

            for cn_dir in folder_paths.get_folder_paths("custom_nodes"):
                if cn_dir not in candidate_parents:
                    candidate_parents.append(cn_dir)
        except Exception:
            pass

        # 2. Check environment variables for standalone developer testing outside ComfyUI runtime
        env_cn = os.environ.get("COMFYUI_CUSTOM_NODES")
        if env_cn and os.path.exists(env_cn) and env_cn not in candidate_parents:
            candidate_parents.append(env_cn)
        env_path = os.environ.get("COMFYUI_PATH")
        if env_path:
            p_cn = os.path.join(env_path, "custom_nodes")
            if os.path.exists(p_cn) and p_cn not in candidate_parents:
                candidate_parents.append(p_cn)

        models_tts_dir = os.path.join(now_dir, "models", "TTS")

        for name in fallback_names:
            possible_paths = [os.path.join(parent, name) for parent in candidate_parents]
            possible_paths.append(os.path.join(models_tts_dir, name))
            possible_paths.append(name)

            for p in possible_paths:
                if os.path.exists(p) and p not in sys.path:
                    sys.path.insert(0, p)
                    try:
                        __import__(package_name)
                        _ENGINE_IMPORT_ERRORS.pop(package_name, None)
                        if engine_key:
                            _ENGINE_IMPORT_ERRORS.pop(engine_key, None)
                        return True
                    except ImportError:
                        # STRICT: Do not overwrite the primary reported error with fallback scan failures
                        pass
        return False


# =============================================================================
# ComfyUI Native AUDIO Tensor Contract & Marshalling Bridge
# =============================================================================
def resolve_audio_input(audio_input: Any, scratch_dir: str | None = None) -> str:
    """Resolve ComfyUI standard AUDIO dictionary or legacy AUDIOPATH string to a usable disk file path.

    Args:
        audio_input: ComfyUI dictionary ('waveform', 'sample_rate') or file path string.
        scratch_dir: Optional custom scratch output folder.

    Returns:
        Absolute path to WAV file on disk ready for engine evaluation.
    """
    if isinstance(audio_input, str):
        return audio_input

    if isinstance(audio_input, dict) and "waveform" in audio_input:
        waveform = audio_input["waveform"]
        sample_rate = int(audio_input.get("sample_rate", 24000))

        # Ensure 2D tensor [channels, samples] for saving
        if isinstance(waveform, torch.Tensor):
            if waveform.ndim == 3:
                waveform = waveform.squeeze(0)
            audio_tensor = waveform.cpu()
        else:
            audio_tensor = torch.as_tensor(waveform).cpu()
            if audio_tensor.ndim == 3:
                audio_tensor = audio_tensor.squeeze(0)

        resolved_scratch: str = scratch_dir or ""
        if not resolved_scratch:
            try:
                import folder_paths as _fp

                resolved_scratch = str(_fp.get_temp_directory())
            except Exception:
                now_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                resolved_scratch = os.path.join(now_dir, "_scratch", "temp_audio")
        os.makedirs(resolved_scratch, exist_ok=True)

        import uuid

        temp_filename = f"input_audio_{uuid.uuid4().hex[:8]}.wav"
        temp_path = os.path.join(resolved_scratch, temp_filename)

        try:
            import soundfile as sf

            out_arr = audio_tensor.numpy()
            if out_arr.ndim > 1:
                out_arr = out_arr.T
            sf.write(temp_path, out_arr, sample_rate)
        except Exception:
            import torchaudio

            if audio_tensor.ndim == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            torchaudio.save(temp_path, audio_tensor, sample_rate)

        return temp_path

    raise ValueError(
        f"[TTSS] Unrecognized audio input format: {type(audio_input)}. Expected ComfyUI 'AUDIO' dictionary or file path."
    )


def sanitize_output_audio_path(
    output_dir: str,
    filename: str = "output",
    fmt: str = "wav",
    add_timestamp: bool = True,
    *,
    timestamp: int | None = None,
) -> tuple[str, str]:
    """Build a traversal-safe audio output path strictly inside ``output_dir``.

    Allows clean relative subdirectories (e.g. ``"el1/scene_01"``) while stripping
    drive roots, leading slashes, ``..`` segments, and invalid filename characters.
    Returns ``(absolute_path, relative_subfolder_posix)``.
    """
    import time as _time

    base_dir = Path(output_dir).resolve()
    ext = re.sub(r"[^a-z0-9]", "", (fmt or "wav").strip().lower()) or "wav"

    raw_str = str(filename or "").replace("\\", "/").strip()
    # Reject Windows drive prefixes like "C:/..." or "C:foo"
    if re.match(r"^[A-Za-z]:", raw_str):
        raw_str = raw_str[2:]

    safe_parts: list[str] = []
    for part in raw_str.split("/"):
        cleaned = re.sub(r'[:*?"<>|\x00-\x1f]', "_", part.strip())
        if not cleaned or cleaned in (".", ".."):
            continue
        safe_parts.append(cleaned)

    if not safe_parts:
        safe_parts = ["output"]

    stem = safe_parts[-1]
    known_exts = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")
    if stem.lower().endswith(known_exts) or stem.lower().endswith(f".{ext}"):
        stem = os.path.splitext(stem)[0] or "output"

    if add_timestamp:
        ts = int(_time.time()) if timestamp is None else int(timestamp)
        leaf = f"{stem}_{ts}.{ext}"
    else:
        leaf = f"{stem}.{ext}"

    rel_parts = [*safe_parts[:-1], leaf]
    candidate = (base_dir.joinpath(*rel_parts)).resolve()
    if not candidate.is_relative_to(base_dir):
        candidate = (base_dir / leaf).resolve()

    rel_parent = candidate.parent.relative_to(base_dir).as_posix()
    subfolder = "" if rel_parent == "." else rel_parent
    return (str(candidate), subfolder)


@overload
def validate_and_resolve_audio(
    audio_input: Any,
    param_name: str = "audio",
    required: Literal[True] = True,
    scratch_dir: str | None = None,
) -> str: ...


@overload
def validate_and_resolve_audio(
    audio_input: Any,
    param_name: str = "audio",
    required: Literal[False] = ...,
    scratch_dir: str | None = None,
) -> str | None: ...


@overload
def validate_and_resolve_audio(
    audio_input: Any,
    param_name: str = "audio",
    required: bool = True,
    scratch_dir: str | None = None,
) -> str | None: ...


def validate_and_resolve_audio(
    audio_input: Any,
    param_name: str = "audio",
    required: bool = True,
    scratch_dir: str | None = None,
) -> str | None:
    """Validate and resolve ComfyUI audio input with clear, user-friendly error messaging.

    Args:
        audio_input: ComfyUI standard AUDIO dictionary, legacy AUDIOPATH string, or None.
        param_name: Name of the node input port for informative error display.
        required: Whether a missing input should trigger a clear ValueError.
        scratch_dir: Optional destination directory for saving RAM tensors.

    Returns:
        Resolved absolute disk file path, or None if optional and unattached.
    """
    if audio_input is None or audio_input == "":
        if required:
            raise ValueError(
                f"[TTSS] Missing required input on port '{param_name}'. Please connect a valid audio source (such as 'TTSS Load Audio' or standard ComfyUI 'Load Audio' node)."
            )
        return None

    try:
        resolved_path = resolve_audio_input(audio_input, scratch_dir=scratch_dir)
    except Exception as e:
        raise ValueError(f"[TTSS] Failed to process audio data received on port '{param_name}': {e}")

    if not resolved_path or not os.path.exists(resolved_path):
        if required:
            raise FileNotFoundError(
                f"[TTSS] Audio file for port '{param_name}' could not be found at path: '{resolved_path}'. Please check that the upstream node successfully loaded or generated the audio."
            )
        return None

    return resolved_path


def create_comfy_audio_output(file_path: str) -> tuple[dict[str, Any], str]:
    """Create dual ComfyUI standard AUDIO dictionary and legacy path tuple from generated audio file.

    Args:
        file_path: Absolute path to synthesized or cropped audio file.

    Returns:
        Tuple of (audio_dict, file_path) where audio_dict conforms to ComfyUI AUDIO tensor standard.
    """
    waveform, sample_rate = load_audio_waveform(file_path, mono=False, return_numpy=False)
    # ComfyUI requires shape [batch, channels, samples] e.g. [1, channels, samples]
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)

    audio_dict = {"waveform": waveform, "sample_rate": sample_rate}
    return (audio_dict, file_path)
