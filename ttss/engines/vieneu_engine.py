"""
VieNeu-TTS Engine Adapter - Native Vietnamese Text-to-Speech & Zero-Shot Voice Cloning (v3 Turbo 48kHz / v3 Nano 24kHz).
Supports dynamic preset discovery from installed VieNeu SDK metadata, ONNX CPU or PyTorch GPU backends,
zero-shot voice cloning (3-5s clip), and emotion tags ([cười], [thở dài], [hắng giọng]).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from ..constants import VIENEU_MODEL_LIST, load_vieneu_preset_voices
from ..manager import MODEL_MANAGER
from ..utils import get_engine_models_dir, resolve_engine_import
from . import TTSEngine


def _canonical_vieneu_voice_name(voice_label: str | None) -> str | None:
    """Extract canonical preset voice ID from formatted dropdown label.

    Examples:
        '⭐ Hải Đăng — Nam · Bắc · Phong cách tự nhiên' -> 'Hải Đăng'
        'Xuân Vĩnh (Nam · Giọng Nam · Tự nhiên)' -> 'Xuân Vĩnh'
        'zero_shot' -> None
    """
    if not voice_label:
        return None
    cleaned = voice_label.strip()
    if cleaned.lower() in ("zero_shot", "auto", "default"):
        return None
    cleaned = cleaned.lstrip("⭐").strip()
    if " — " in cleaned:
        cleaned = cleaned.split(" — ", 1)[0].strip()
    elif " (" in cleaned:
        cleaned = cleaned.split(" (", 1)[0].strip()
    return cleaned or None


class VieNeuEngine(TTSEngine):
    """Native VieNeu-TTS adapter for Vietnamese voice cloning and 48kHz synthesis."""

    name: str = "vieneu"
    supports_voice_cloning: bool = True
    supports_emotion_tags: bool = True
    supports_streaming: bool = False
    requires_gpu: bool = False  # Supports both PyTorch GPU and torch-free ONNX CPU

    def __init__(self, models_path: str = "") -> None:
        self.models_path: str = models_path
        self.default_model: str = VIENEU_MODEL_LIST[0]
        if models_path:
            os.makedirs(os.path.join(models_path, "vieneu"), exist_ok=True)
        else:
            get_engine_models_dir("vieneu")

    def is_available(self) -> bool:
        """Check if vieneu package is installed."""
        return resolve_engine_import(
            "vieneu",
            ["vieneu", "VieNeu-TTS", "vieneu_tts"],
            engine_key=self.name,
        )

    def get_models(self) -> list[str]:
        """Return supported VieNeu runtime modes/variants."""
        return list(VIENEU_MODEL_LIST)

    def get_voices(self) -> list[str]:
        """Dynamically return preset voices from installed VieNeu SDK metadata without loading model weights."""
        return load_vieneu_preset_voices()

    def synthesize(
        self,
        text: str,
        output_file: str,
        voice: str = "⭐ Hải Đăng — Nam · Bắc · Phong cách tự nhiên",
        speed: float = 1.0,
        **kwargs: Any,
    ) -> str:
        """Synthesize Vietnamese speech using VieNeu-TTS v3 Turbo / v3 Nano."""
        if not self.is_available():
            raise RuntimeError(
                "VieNeu-TTS library is not installed in the current virtual environment. "
                f"Diagnostic details: {self.get_dependency_error()}"
            )

        reference_audio: str | None = kwargs.get("reference_audio", kwargs.get("ref_audio_path"))
        model_variant: str = str(kwargs.get("model_variant") or kwargs.get("model") or self.default_model)
        denoise_ref: bool = bool(kwargs.get("denoise", True))

        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tts_instance: Any = MODEL_MANAGER.get_vieneu(model_variant=model_variant, device=device)
        sample_rate: int = int(
            getattr(tts_instance, "sample_rate", 24000 if "nano" in model_variant.lower() else 48000)
        )

        # Optional custom Southern LoRA adapter (only applies on PyTorch backend when present)
        if self.models_path and getattr(tts_instance, "backend", "") == "pytorch":
            lora_dir = os.path.join(self.models_path, "vieneu", "lora_southern")
            if os.path.exists(os.path.join(lora_dir, "adapter_model.safetensors")) and hasattr(tts_instance, "engine"):
                try:
                    model_obj: Any = getattr(tts_instance.engine, "model", None)
                    if model_obj is not None and not getattr(model_obj, "_lora_southern_loaded", False):
                        from peft import PeftModel

                        model_class: Any = model_obj.__class__
                        model_class.get_input_embeddings = lambda self_m: getattr(self_m, "text_embeddings", None)
                        model_class.set_input_embeddings = lambda self_m, val: setattr(self_m, "text_embeddings", val)
                        model_class.prepare_inputs_for_generation = lambda _self_m, *_a, **_kw: {}
                        peft_model: Any = PeftModel.from_pretrained(model_obj, lora_dir)
                        tts_instance.engine.model = peft_model.merge_and_unload()
                        tts_instance.engine.model._lora_southern_loaded = True
                except Exception as e:
                    print(f"[TTSS VieNeu] Optional Southern LoRA skipped: {e}")

        ref_clip: str | None = reference_audio if (reference_audio and os.path.exists(reference_audio)) else None
        target_voice: str | None = _canonical_vieneu_voice_name(voice)

        # If voice is zero_shot without ref_audio, fall back cleanly to SDK default voice
        if ref_clip is None and target_voice is None:
            target_voice = getattr(tts_instance, "_default_voice", "Hải Đăng")

        if not hasattr(tts_instance, "infer"):
            raise RuntimeError("[TTSS VieNeu] Loaded Vieneu instance is missing 'infer' method.")

        infer_kwargs: dict[str, Any] = {"text": text}
        if ref_clip is not None:
            infer_kwargs["ref_audio"] = ref_clip
            infer_kwargs["denoise"] = denoise_ref
        elif target_voice is not None:
            infer_kwargs["voice"] = target_voice

        audio_out: Any = tts_instance.infer(**infer_kwargs)
        if isinstance(audio_out, torch.Tensor):
            wav_np = audio_out.detach().cpu().float().squeeze().numpy()
        else:
            wav_np = np.asarray(audio_out, dtype=np.float32).squeeze()

        # Apply clean time-stretch if speed != 1.0 (v3turbo infer has no native speed arg)
        if abs(float(speed) - 1.0) > 0.02 and wav_np.size > 0:
            try:
                import librosa

                wav_np = librosa.effects.time_stretch(wav_np, rate=float(speed))
            except Exception as e:
                print(f"[TTSS VieNeu] Speed adjustment skipped: {e}")

        import soundfile as sf

        sf.write(output_file, wav_np, sample_rate)
        return output_file

    def cleanup(self) -> None:
        """Release resources allocated for VieNeu."""
        MODEL_MANAGER.unload_vieneu()
