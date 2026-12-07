"""Integration Test for active Zero-Shot Voice Cloning Engines (VieNeu-TTS v3 & CosyVoice)."""

from __future__ import annotations

import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ttss.engines.cosyvoice_engine import CosyVoiceEngine
from ttss.engines.vieneu_engine import VieNeuEngine
from ttss.utils import get_paths


def main() -> int:
    _, _, models_path, *_ = get_paths()
    ref_audio = os.path.join(ROOT_DIR, "voice_samples", "sample_ref.wav")
    out_dir = os.path.join(ROOT_DIR, "_scratch", "voice_cloning_tests")
    os.makedirs(out_dir, exist_ok=True)

    text_vi = "Xin chào, đây là kiểm thử nhân bản giọng nói tiếng Việt cục bộ bằng VieNeu-TTS v3 Turbo."
    text_en = "Hello, this is a zero-shot multilingual voice cloning verification test."

    engines = [
        ("vieneu", VieNeuEngine(models_path), text_vi, {"model_variant": "VieNeu-v3-Turbo (48kHz — CPU/ONNX)"}),
        ("cosyvoice", CosyVoiceEngine(models_path), text_en, {"model": "CosyVoice2-0.5B"}),
    ]

    failures = 0
    for name, eng, text, kw in engines:
        if not eng.is_available():
            print(f"[SKIP] {name}: {eng.get_dependency_error()}")
            continue
        out_path = os.path.join(out_dir, f"clone_{name}.wav")
        t0 = time.time()
        try:
            eng.synthesize(text=text, output_file=out_path, voice="zero_shot", reference_audio=ref_audio, **kw)
            assert os.path.exists(out_path) and os.path.getsize(out_path) > 1000
            print(f"[PASS] {name}: {os.path.getsize(out_path) / 1024:.1f} KB in {time.time() - t0:.2f}s")
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failures += 1
        finally:
            eng.cleanup()

    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
