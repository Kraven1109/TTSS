"""
TTSS Audio DSP & Utility Nodes.
Provides reference audio loading, studio DSP normalization (-1.0 dBFS), mixing, preview, and saving.
"""

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:
    folder_paths: Any = None

try:
    from .ttss.audio_preprocess import apply_peak_headroom, preprocess_reference_waveform
    from .ttss.utils import (
        create_comfy_audio_output,
        enhance_audio_waveform,
        get_paths,
        load_audio_waveform,
        sanitize_output_audio_path,
        validate_and_resolve_audio,
    )
except ImportError:
    from ttss.audio_preprocess import apply_peak_headroom, preprocess_reference_waveform
    from ttss.utils import (
        create_comfy_audio_output,
        enhance_audio_waveform,
        get_paths,
        load_audio_waveform,
        sanitize_output_audio_path,
        validate_and_resolve_audio,
    )


class TTSSLoadAudio:
    """Load reference audio with optional time slicing and absolute path support."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        input_dir = folder_paths.get_input_directory()
        audio_files = ["(none)"]
        if os.path.exists(input_dir):
            for f in os.listdir(input_dir):
                if f.lower().endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac")):
                    audio_files.append(f)

        return {
            "required": {
                "audio": (audio_files, {"default": audio_files[0]}),
                "enhance_speech": ("BOOLEAN", {"default": True}),
                "start_time_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
                "end_time_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
            },
            "optional": {
                "custom_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("audio", "audio_path")
    FUNCTION = "load_audio"
    CATEGORY = "🔊 TTSS"

    def load_audio(
        self,
        audio: str = "(none)",
        enhance_speech: bool = True,
        start_time_s: float = 0.0,
        end_time_s: float = 0.0,
        custom_path: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Load, optionally slice and enhance reference audio."""
        if custom_path and custom_path.strip():
            raw_path = custom_path.strip().strip('"').strip("'")
            audio_path = os.path.abspath(os.path.expanduser(raw_path))
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"[TTSS] Audio file not found at custom path: '{audio_path}'")
        elif audio and audio != "(none)":
            audio_path = folder_paths.get_annotated_filepath(audio)
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"[TTSS] Audio file not found in input directory: '{audio}'")
        else:
            raise ValueError("[TTSS] No audio file specified. Pick a file or specify a custom_path.")

        need_slice = end_time_s > start_time_s >= 0.0
        if need_slice or enhance_speech:
            waveform, sample_rate = load_audio_waveform(audio_path, mono=False, return_numpy=False)
            if need_slice:
                start_idx = int(start_time_s * sample_rate)
                end_idx = min(int(end_time_s * sample_rate), waveform.shape[-1])
                if end_idx > start_idx:
                    waveform = waveform[..., start_idx:end_idx]

            if enhance_speech:
                waveform, decision = preprocess_reference_waveform(waveform, sample_rate, mode="auto")
                prof = decision.profile
                action = "dynaudnorm applied" if decision.should_normalize else "headroom-only"
                print(
                    f"[TTSS] Reference sample profile: p90={prof.p90_db:.1f} dBFS, "
                    f"snr={prof.snr_db:.1f} dB, spread={prof.block_spread_db:.1f} dB "
                    f"-> {decision.reason} ({action})"
                )

            temp_dir = folder_paths.get_temp_directory()
            os.makedirs(temp_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(audio_path))[0]
            crop_path = os.path.join(temp_dir, f"proc_{start_time_s}_{end_time_s}_{base_name}.wav")

            import soundfile as sf

            out_arr = waveform.cpu().numpy()
            while out_arr.ndim > 2:
                out_arr = out_arr.squeeze(0)
            if out_arr.ndim > 1 and out_arr.shape[0] < out_arr.shape[-1]:
                out_arr = out_arr.T
            sf.write(crop_path, out_arr, sample_rate)
            audio_path = crop_path

        return create_comfy_audio_output(audio_path)


class TTSSLoadSRT:
    """Load and parse Subtitle (SRT) files for downstream TTS synthesis."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        input_dir = folder_paths.get_input_directory()
        srt_files = ["(none)"]
        if os.path.exists(input_dir):
            for f in os.listdir(input_dir):
                if f.lower().endswith(".srt"):
                    srt_files.append(f)

        return {
            "required": {
                "srt_file": (srt_files, {"default": srt_files[0]}),
            },
            "optional": {
                "custom_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("SRTPATH",)
    RETURN_NAMES = ("srt_path",)
    FUNCTION = "load_srt"
    CATEGORY = "🔊 TTSS"

    def load_srt(self, srt_file: str = "(none)", custom_path: str = "") -> tuple[str]:
        """Resolve absolute path to subtitle SRT file."""
        if custom_path and custom_path.strip():
            raw_path = custom_path.strip().strip('"').strip("'")
            srt_path = os.path.abspath(os.path.expanduser(raw_path))
            if not os.path.exists(srt_path):
                raise FileNotFoundError(f"[TTSS] SRT file not found at custom path: '{srt_path}'")
        elif srt_file and srt_file != "(none)":
            srt_path = folder_paths.get_annotated_filepath(srt_file)
            if not os.path.exists(srt_path):
                raise FileNotFoundError(f"[TTSS] SRT file not found in input directory: '{srt_file}'")
        else:
            raise ValueError("[TTSS] No SRT subtitle file specified.")

        return (srt_path,)


class TTSSEnhanceAudio:
    """
    Studio Audio Normalization & DSP Node.
    Provides -1.0 dBFS studio target normalization, bandpass filtering, and zero-distortion leveling.
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "audio": ("AUDIO",),
                "target_dbfs": ("FLOAT", {"default": -1.0, "min": -40.0, "max": 0.0, "step": 0.5}),
                "denoise_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "highpass_cutoff_hz": ("FLOAT", {"default": 50.0, "min": 20.0, "max": 500.0, "step": 10.0}),
                "lowpass_cutoff_hz": ("FLOAT", {"default": 16000.0, "min": 4000.0, "max": 24000.0, "step": 500.0}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("enhanced_audio", "enhanced_audio_path")
    FUNCTION = "enhance_audio"
    CATEGORY = "🔊 TTSS"

    def enhance_audio(
        self,
        audio: Any,
        target_dbfs: float = -1.0,
        denoise_strength: float = 0.0,
        highpass_cutoff_hz: float = 50.0,
        lowpass_cutoff_hz: float = 16000.0,
    ) -> tuple[dict[str, Any], str]:
        """Perform studio DSP enhancement and normalization."""
        _, output_path, _, _, _, _, _, _ = get_paths()
        os.makedirs(output_path, exist_ok=True)

        resolved_path = validate_and_resolve_audio(audio, param_name="audio", required=True)
        waveform, sample_rate = load_audio_waveform(resolved_path, mono=False, return_numpy=False)

        enhanced_wf = enhance_audio_waveform(
            waveform=waveform,
            sample_rate=sample_rate,
            highpass_freq=float(highpass_cutoff_hz),
            lowpass_freq=float(lowpass_cutoff_hz),
            denoise_strength=float(denoise_strength),
            target_dbfs=float(target_dbfs),
        )

        file_hash = hashlib.md5(f"{resolved_path}_{target_dbfs}_{time.time()}".encode()).hexdigest()[:8]
        out_file = os.path.join(output_path, f"enhanced_{file_hash}.wav")

        import soundfile as sf

        out_arr = enhanced_wf.cpu().numpy()
        while out_arr.ndim > 2:
            out_arr = out_arr.squeeze(0)
        if out_arr.ndim > 1 and out_arr.shape[0] < out_arr.shape[-1]:
            out_arr = out_arr.T
        sf.write(out_file, out_arr, sample_rate)

        return create_comfy_audio_output(out_file)


class TTSSCombineAudio:
    """Concatenate and mix multiple audio streams with configurable gap."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "audio1": ("AUDIO",),
            },
            "optional": {
                "audio2": ("AUDIO",),
                "audio3": ("AUDIO",),
                "audio4": ("AUDIO",),
                "gap_ms": ("INT", {"default": 200, "min": 0, "max": 5000, "step": 50}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("combined_audio", "combined_audio_path")
    FUNCTION = "combine_audio"
    CATEGORY = "🔊 TTSS"

    def combine_audio(
        self,
        audio1: Any,
        audio2: Any | None = None,
        audio3: Any | None = None,
        audio4: Any | None = None,
        gap_ms: int = 200,
    ) -> tuple[dict[str, Any], str]:
        """Combine audio streams into a single waveform."""
        _, output_path, _, _, _, _, _, _ = get_paths()
        os.makedirs(output_path, exist_ok=True)

        inputs = [a for a in [audio1, audio2, audio3, audio4] if a is not None]
        paths = [validate_and_resolve_audio(a, param_name="audio", required=True) for a in inputs]

        import torch

        waveforms = []
        target_sr = 22050
        for p in paths:
            wf, sr = load_audio_waveform(p, target_sr=target_sr, mono=True, return_numpy=False)
            waveforms.append(wf)

        gap_samples = int((gap_ms / 1000.0) * target_sr)
        gap_tensor = torch.zeros((1, gap_samples), dtype=waveforms[0].dtype)

        combined_list = []
        for i, wf in enumerate(waveforms):
            combined_list.append(wf)
            if i < len(waveforms) - 1 and gap_samples > 0:
                combined_list.append(gap_tensor)

        combined_wf = torch.cat(combined_list, dim=-1)
        file_hash = hashlib.md5(f"comb_{len(paths)}_{time.time()}".encode()).hexdigest()[:8]
        out_file = os.path.join(output_path, f"combined_{file_hash}.wav")

        import soundfile as sf

        sf.write(out_file, combined_wf.squeeze(0).cpu().numpy(), target_sr)

        return create_comfy_audio_output(out_file)


class TTSSPreviewAudio:
    """Preview audio in ComfyUI frontend waveform player."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("audio", "audio_path")
    OUTPUT_NODE = True
    FUNCTION = "preview"
    CATEGORY = "🔊 TTSS"

    def preview(self, audio: Any) -> dict[str, Any]:
        """Pass through audio and emit UI preview event."""
        audio_path = validate_and_resolve_audio(audio, param_name="audio", required=True)
        filename = os.path.basename(audio_path)
        subfolder = ""

        output_dir = folder_paths.get_output_directory()
        temp_dir = folder_paths.get_temp_directory()
        if audio_path.startswith(temp_dir):
            file_type = "temp"
            rel = os.path.relpath(audio_path, temp_dir)
            subfolder = os.path.dirname(rel)
        else:
            file_type = "output"
            if audio_path.startswith(output_dir):
                rel = os.path.relpath(audio_path, output_dir)
                subfolder = os.path.dirname(rel)

        audio_obj, path = create_comfy_audio_output(audio_path)
        return {
            "ui": {
                "audio": [
                    {
                        "filename": filename,
                        "subfolder": subfolder,
                        "type": file_type,
                    }
                ]
            },
            "result": (audio_obj, path),
        }


class TTSSSaveAudio:
    """Save audio to disk natively with custom filename and format."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # pragma: no mutate block
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename": ("STRING", {"default": "output"}),
            },
            "optional": {
                "format": (["wav", "mp3", "flac", "ogg"], {"default": "wav"}),
                "add_timestamp": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    OUTPUT_NODE = True
    FUNCTION = "save_audio"
    CATEGORY = "🔊 TTSS"

    def save_audio(
        self, audio: Any, filename: str = "output", format: str = "wav", add_timestamp: bool = True
    ) -> dict[str, Any]:
        """Save audio safely inside output directory and emit ComfyUI audio UI payload."""
        output_dir = folder_paths.get_output_directory()
        os.makedirs(output_dir, exist_ok=True)

        audio_path = validate_and_resolve_audio(audio, param_name="audio", required=True)
        waveform, sample_rate = load_audio_waveform(audio_path, mono=False, return_numpy=False)

        out_path, subfolder = sanitize_output_audio_path(
            output_dir,
            filename=filename,
            fmt=format,
            add_timestamp=add_timestamp,
        )
        out_parent = os.path.dirname(out_path)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)

        import soundfile as sf

        out_arr = waveform.cpu().numpy()
        while out_arr.ndim > 2:
            out_arr = out_arr.squeeze(0)
        if out_arr.ndim > 1 and out_arr.shape[0] < out_arr.shape[-1]:
            out_arr = out_arr.T
        out_arr = apply_peak_headroom(out_arr, ceiling=0.944, threshold=0.98)
        sf.write(out_path, out_arr, sample_rate)

        ui_filename = os.path.basename(out_path)
        print(f"[TTSS] Audio successfully saved to: {out_path}")
        return {
            "ui": {
                "audio": [
                    {
                        "filename": ui_filename,
                        "subfolder": subfolder,
                        "type": "output",
                    }
                ]
            },
            "result": (out_path,),
        }
