"""
Kokoro Engine - Lightweight neural TTS (82M params, ONNX Runtime).
"""

import os

import numpy as np

from ..constants import KOKORO_LANGS, KOKORO_VOICES
from ..manager import MODEL_MANAGER
from . import TTSEngine


class KokoroEngine(TTSEngine):
    """Kokoro TTS engine using ONNX Runtime."""

    name = "kokoro"
    supports_voice_cloning = False
    supports_emotion_tags = False
    supports_streaming = False
    requires_gpu = False  # Works on CPU

    def __init__(self, models_path: str = ""):
        self.models_path = models_path
        if models_path:
            self.kokoro_path = os.path.join(models_path, "kokoro")
            os.makedirs(self.kokoro_path, exist_ok=True)
            self.model_path = os.path.join(self.kokoro_path, "kokoro-v1.0.onnx")
            self.voices_path = os.path.join(self.kokoro_path, "voices-v1.0.bin")
        else:
            self.kokoro_path = ""
            self.model_path = ""
            self.voices_path = ""

    def is_available(self) -> bool:
        """Check if kokoro-onnx is installed."""
        try:
            from kokoro_onnx import Kokoro

            return True
        except ImportError as e:
            from ..utils import record_engine_import_error

            record_engine_import_error(self.name, f"ImportError: {e!s}", engine_key=self.name)
            return False

    def get_voices(self) -> list[str]:
        """Get available Kokoro voices."""
        return KOKORO_VOICES

    def get_languages(self) -> list[str]:
        """Get available language codes."""
        return list(KOKORO_LANGS.keys())

    def _download_models(self):
        """Download Kokoro ONNX models from GitHub releases."""
        import urllib.request

        # GitHub release URLs for kokoro-onnx models
        MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
        VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

        if not os.path.exists(self.model_path):
            print("[Kokoro] Downloading kokoro-v1.0.onnx from GitHub (~300MB)...")
            try:
                urllib.request.urlretrieve(MODEL_URL, self.model_path)
                print(f"[Kokoro] Model downloaded to {self.model_path}")
            except Exception as e:
                raise RuntimeError(f"[Kokoro] Failed to download model: {e}")

        if not os.path.exists(self.voices_path):
            print("[Kokoro] Downloading voices-v1.0.bin from GitHub...")
            try:
                urllib.request.urlretrieve(VOICES_URL, self.voices_path)
                print(f"[Kokoro] Voices downloaded to {self.voices_path}")
            except Exception as e:
                raise RuntimeError(f"[Kokoro] Failed to download voices: {e}")

    def synthesize(
        self, text: str, output_file: str, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a", **kwargs
    ) -> str:
        """Synthesize speech using Kokoro."""
        import re

        import soundfile as sf

        # Ensure models are downloaded
        if not os.path.exists(self.model_path) or not os.path.exists(self.voices_path):
            self._download_models()

        # Map language code
        lang_map = {
            "a": "en-us",
            "b": "en-gb",
            "e": "es",
            "f": "fr-fr",
            "h": "hi",
            "i": "it",
            "j": "ja",
            "p": "pt-br",
            "z": "zh",
        }
        lang = lang_map.get(lang_code, "en-us")

        # Get cached model
        kokoro = MODEL_MANAGER.get_kokoro(self.model_path, self.voices_path)

        # Split text for long-form processing
        max_phonemes = 400
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1 or len(text) < 200:
            text_chunks = [text]
        else:
            text_chunks = []
            current_chunk = ""
            for sentence in sentences:
                if len(current_chunk + sentence) * 1.5 < max_phonemes:
                    current_chunk += sentence + " "
                else:
                    if current_chunk:
                        text_chunks.append(current_chunk.strip())
                    current_chunk = sentence + " "
            if current_chunk:
                text_chunks.append(current_chunk.strip())

        # Process chunks
        all_audio = []
        sample_rate = None

        for chunk in text_chunks:
            try:
                samples, sr = kokoro.create(chunk, voice=voice, speed=speed, lang=lang)
                if sample_rate is None:
                    sample_rate = sr
                samples = np.asarray(samples).flatten()
                all_audio.append(samples)
            except Exception as e:
                print(f"[Kokoro] Chunk error: {e}")
                continue

        if not all_audio:
            raise RuntimeError("[Kokoro] No audio generated")

        final_audio = np.concatenate(all_audio, axis=0)
        sf.write(output_file, final_audio, sample_rate)

        return output_file

    def cleanup(self):
        """Unload Kokoro model."""
        MODEL_MANAGER.unload_kokoro(self.model_path, self.voices_path)
