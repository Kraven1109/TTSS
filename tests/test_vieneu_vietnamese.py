"""
Formal Integration Test for VieNeu-TTS Native Vietnamese Zero-Shot Voice Cloning.
Validates synthesis output WAV generation using reference audio sample_ref.wav and text_sample.txt.
"""

import os
import sys
import time
from typing import Any

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ttss.engines.vieneu_engine import VieNeuEngine
from ttss.utils import get_paths

_, _, MODELS_DIR, _, _, _, _, _ = get_paths()
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", "voice_cloning")
os.makedirs(OUTPUT_DIR, exist_ok=True)

REF_AUDIO = os.path.join(ROOT_DIR, "voice_samples", "sample_ref.wav")
REF_TXT = os.path.join(ROOT_DIR, "voice_samples", "sample_ref.txt")
SAMPLE_TXT = os.path.join(ROOT_DIR, "voice_samples", "text_sample.txt")


def test_vieneu_vietnamese_synthesis() -> bool:
    print("\n" + "=" * 80)
    print("Testing VieNeu-TTS Zero-Shot Vietnamese Voice Cloning")
    print("=" * 80)

    engine = VieNeuEngine(MODELS_DIR)
    if not engine.is_available():
        print(f"⏭️ VieNeu-TTS engine not available in environment: {engine.get_dependency_error()} — SKIPPED")
        return "SKIPPED"

    try:
        with open(REF_TXT, encoding="utf-8") as f:
            prompt_transcript = f.read().strip()
    except Exception:
        prompt_transcript = "chính sách, minh bạch, mang lại giá trị bền vững cho công ty, nhà phân phối và khách hàng."

    try:
        with open(SAMPLE_TXT, encoding="utf-8") as f:
            sample_text = f.read().strip()
    except Exception:
        sample_text = "Đây là bản kiểm thử khả năng sao chép giọng nói zero-shot chất lượng cao."

    print(f"[x] Reference Audio: {REF_AUDIO} (exists: {os.path.exists(REF_AUDIO)})")
    print(f"[x] Prompt Transcript: {prompt_transcript}")
    print(f"[x] Target Text ({len(sample_text)} chars): {sample_text[:80]}...")

    output_file = os.path.join(OUTPUT_DIR, "clone_vieneu_vietnamese.wav")
    start_t = time.time()
    try:
        res = engine.synthesize(
            text=sample_text,
            output_file=output_file,
            voice="zero_shot",
            speed=1.0,
            reference_audio=REF_AUDIO,
            prompt_text=prompt_transcript
        )
        elapsed = time.time() - start_t
        if os.path.exists(res) and os.path.getsize(res) > 1000:
            mb = os.path.getsize(res) / (1024 * 1024)
            print(f"🎉 SUCCESS! Audio generated: {res} ({mb:.2f} MB in {elapsed:.2f}s)")
            return True
        else:
            print(f"❌ Failed: Audio file was not created or empty at {res}")
            return False
    except Exception as e:
        print(f"❌ Error during VieNeu synthesis: {e}")
        return False
    finally:
        engine.cleanup()


def main() -> int:
    res = test_vieneu_vietnamese_synthesis()
    if res == "SKIPPED":
        return 0
    return 0 if res is True else 1


if __name__ == "__main__":
    sys.exit(main())
