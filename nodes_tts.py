"""
TTSS Text-to-Speech Node Module.
Unified dynamic Text-to-Speech synthesis node whose model, language, and voice dropdowns
adapt automatically to the selected engine via /ttss/catalog and js/ttss_dynamic_ui.js.
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

try:
    from .ttss.catalog_service import build_engine_catalog
    from .ttss.constants import (
        COSYVOICE_VOICES,
        DEPRECATED_ENGINES,
        KOKORO_LANGS,
        KOKORO_VOICES,
        TTS_ENGINES,
    )
    from .ttss.utils import (
        create_comfy_audio_output,
        get_paths,
        resolve_audio_input,
        sanitize_text,
    )
except ImportError:
    from ttss.catalog_service import build_engine_catalog
    from ttss.constants import (
        COSYVOICE_VOICES,
        DEPRECATED_ENGINES,
        KOKORO_LANGS,
        KOKORO_VOICES,
        TTS_ENGINES,
    )
    from ttss.utils import (
        create_comfy_audio_output,
        get_paths,
        resolve_audio_input,
        sanitize_text,
    )


class TTSSTextToSpeech:
    """Dynamic Multi-Engine Text-to-Speech Node (Edge-TTS, VieNeu-TTS v3, Kokoro ONNX, CosyVoice 2/3)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        catalog = build_engine_catalog()
        unions = catalog["unions"]
        edge_meta = catalog["engines"]["edge-tts"]

        all_models = unions["tts_models"] or ["default"]
        all_languages = unions["tts_languages"] or ["Vietnamese (vi-VN)"]
        all_voices = unions["tts_voices"] or ["vi-VN-NamMinhNeural"]

        default_voice = edge_meta.get("default_voice", all_voices[0])
        if default_voice not in all_voices:
            default_voice = all_voices[0]

        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "default": "Xin chào, đây là hệ thống tổng hợp giọng nói cục bộ thế hệ mới.",
                        "multiline": True,
                    },
                ),
                "engine": (list(TTS_ENGINES), {"default": "edge-tts"}),
                "model": (all_models, {"default": "default"}),
                "language": (all_languages, {"default": "Vietnamese (vi-VN)"}),
                "voice": (all_voices, {"default": default_voice}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "text_input": ("STRING", {"forceInput": True}),
                "srt_input": ("SRTPATH",),
                "context_audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIOPATH")
    RETURN_NAMES = ("audio", "audio_path")
    FUNCTION = "synthesize"
    CATEGORY = "🔊 TTSS"

    def synthesize(
        self,
        text: str,
        engine: str,
        model: str = "default",
        language: str = "Vietnamese (vi-VN)",
        voice: str = "vi-VN-NamMinhNeural",
        speed: float = 1.0,
        text_input: str | None = None,
        srt_input: str | None = None,
        context_audio: Any | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], str]:
        """Execute text synthesis using the selected engine with smart voice/model fallback."""
        if engine in DEPRECATED_ENGINES:
            raise ValueError(f"[TTSS] Engine '{engine}' is deprecated. {DEPRECATED_ENGINES[engine]}")

        _, output_path, tts_models_path, *_ = get_paths()
        os.makedirs(output_path, exist_ok=True)

        final_text = self._build_text(text, text_input, srt_input)
        if not final_text:
            raise ValueError("[TTSS] No text provided for synthesis.")

        final_text = sanitize_text(final_text, engine)
        text_hash = hashlib.md5(f"{final_text}_{engine}_{model}_{voice}_{speed}_{time.time()}".encode()).hexdigest()[:8]
        timestamp = int(time.time())
        output_file = os.path.join(output_path, f"ttss_{engine}_{timestamp}_{text_hash}.wav")

        print(f"[TTSS] Synthesizing speech: engine='{engine}', model='{model}', voice='{voice}', speed={speed}")

        if engine == "edge-tts":
            try:
                from .ttss.engines.edge_tts_engine import EdgeTTSEngine
            except ImportError:
                from ttss.engines.edge_tts_engine import EdgeTTSEngine

            eng = EdgeTTSEngine(tts_models_path)
            valid_voices = eng.get_voices()
            resolved_voice = (
                voice
                if voice in valid_voices
                else ("vi-VN-NamMinhNeural" if "vi-VN-NamMinhNeural" in valid_voices else valid_voices[0])
            )
            eng.synthesize(text=final_text, output_file=output_file, voice=resolved_voice, speed=speed)

        elif engine == "vieneu":
            try:
                from .ttss.engines.vieneu_engine import VieNeuEngine
            except ImportError:
                from ttss.engines.vieneu_engine import VieNeuEngine

            eng = VieNeuEngine(tts_models_path)
            valid_models = eng.get_models()
            valid_voices = eng.get_voices()
            resolved_model = model if model in valid_models else valid_models[0]
            resolved_ctx = resolve_audio_input(context_audio) if context_audio is not None else None
            if resolved_ctx is not None:
                resolved_voice = "zero_shot"
            elif voice in valid_voices:
                resolved_voice = voice
            else:
                resolved_voice = next((v for v in valid_voices if "Hải Đăng" in v), valid_voices[-1])
            eng.synthesize(
                text=final_text,
                output_file=output_file,
                model_variant=resolved_model,
                voice=resolved_voice,
                speed=speed,
                reference_audio=resolved_ctx,
            )

        elif engine == "kokoro":
            try:
                from .ttss.engines.kokoro_engine import KokoroEngine
            except ImportError:
                from ttss.engines.kokoro_engine import KokoroEngine

            eng = KokoroEngine(tts_models_path)
            resolved_voice = voice if voice in KOKORO_VOICES else "af_heart"
            resolved_lang = language if language in KOKORO_LANGS else "a"
            eng.synthesize(
                text=final_text,
                output_file=output_file,
                voice=resolved_voice,
                lang_code=resolved_lang,
                speed=speed,
            )

        elif engine == "cosyvoice":
            try:
                from .ttss.engines.cosyvoice_engine import CosyVoiceEngine
            except ImportError:
                from ttss.engines.cosyvoice_engine import CosyVoiceEngine

            eng = CosyVoiceEngine(tts_models_path)
            valid_models = eng.get_models()
            resolved_model = model if model in valid_models else valid_models[0]
            resolved_voice = voice if voice in COSYVOICE_VOICES else "cross_lingual"
            resolved_ctx = resolve_audio_input(context_audio) if context_audio is not None else None
            eng.synthesize(
                text=final_text,
                output_file=output_file,
                model=resolved_model,
                voice=resolved_voice,
                speed=speed,
                reference_audio=resolved_ctx,
            )

        else:
            raise ValueError(f"[TTSS] Unsupported TTS engine: '{engine}'. Active engines: {TTS_ENGINES}")

        if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
            raise RuntimeError(f"[TTSS] Failed to generate audio file for engine '{engine}'.")

        return create_comfy_audio_output(output_file)

    def _build_text(self, text: str, text_input: str | None, srt_input: str | None) -> str:
        """Combine primary text, string socket, and parsed SRT subtitle text."""
        parts: list[str] = []
        if text_input and text_input.strip():
            parts.append(text_input.strip())
        elif text and text.strip():
            parts.append(text.strip())
        if srt_input:
            srt_content = self._extract_srt(srt_input)
            if srt_content:
                parts.append(srt_content)
        return " ".join(parts)

    def _extract_srt(self, srt_path: str) -> str:
        """Extract clean subtitle lines from SRT file."""
        if not srt_path or not os.path.exists(srt_path):
            return ""
        try:
            from srt import parse as srt_parse

            with open(srt_path, encoding="utf-8", errors="ignore") as f:
                subs = list(srt_parse(f.read()))
            return " ".join(s.content.strip() for s in subs if s.content.strip())
        except Exception:
            return ""
