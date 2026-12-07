"""Vietnamese TTS Benchmark Suite (Active Engines: Edge-TTS, VieNeu-TTS v3, Kokoro EN sanity)."""

from __future__ import annotations

import os
import sys
import time

import soundfile as sf

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ttss.engines.edge_tts_engine import EdgeTTSEngine
from ttss.engines.kokoro_engine import KokoroEngine
from ttss.engines.vieneu_engine import VieNeuEngine
from ttss.utils import get_paths

_, _, MODELS_DIR, *_ = get_paths()

BENCHMARK_TEXT = (
    "Mỗi ngày, đội ngũ Audit chúng tôi bắt đầu công việc với một mục tiêu chung: "
    "đảm bảo mọi hoạt động bán hàng được thực hiện đúng chính sách, minh bạch và "
    "mang lại giá trị bền vững cho công ty, nhà phân phối và khách hàng."
)

CROPPED_REF_AUDIO = os.path.join(ROOT_DIR, "voice_samples", "sample_ref.wav")
OUTPUT_DIR = os.path.join(ROOT_DIR, "_scratch", "synthesis_outputs", "benchmark")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def test_edge_tts_benchmark() -> None:
    engine = EdgeTTSEngine(MODELS_DIR)
    assert engine.is_available(), "Edge-TTS not available"
    out_path = os.path.join(OUTPUT_DIR, "edge_tts_namminh.wav")
    t0 = time.time()
    res = engine.synthesize(text=BENCHMARK_TEXT, output_file=out_path, voice="vi-VN-NamMinhNeural")
    data, sr = sf.read(res)
    print(f"[PASS] Edge-TTS: {len(data) / sr:.2f}s @ {sr}Hz in {time.time() - t0:.2f}s")
    assert os.path.exists(res) and len(data) > 0


def test_vieneu_vietnamese_benchmark(cpu_only: bool = True) -> None:
    engine = VieNeuEngine(MODELS_DIR)
    assert engine.is_available(), "VieNeu-TTS not available"
    variant = "VieNeu-v3-Turbo (48kHz — CPU/ONNX)" if cpu_only else "VieNeu-v3-Turbo (48kHz — Auto GPU/CPU)"
    out_path = os.path.join(OUTPUT_DIR, "vieneu_v3turbo_mthang.wav")
    t0 = time.time()
    res = engine.synthesize(
        text=BENCHMARK_TEXT,
        output_file=out_path,
        model_variant=variant,
        voice="zero_shot",
        reference_audio=CROPPED_REF_AUDIO,
    )
    data, sr = sf.read(res)
    print(f"[PASS] VieNeu v3 Turbo ({variant}): {len(data) / sr:.2f}s @ {sr}Hz in {time.time() - t0:.2f}s")
    assert os.path.exists(res) and len(data) > 0
    engine.cleanup()


def test_kokoro_benchmark() -> None:
    engine = KokoroEngine(MODELS_DIR)
    assert engine.is_available(), "Kokoro not available"
    out_path = os.path.join(OUTPUT_DIR, "kokoro_en.wav")
    t0 = time.time()
    res = engine.synthesize(
        text="Hello, this is a fast offline Kokoro synthesis check.",
        output_file=out_path,
        voice="af_heart",
    )
    data, sr = sf.read(res)
    print(f"[PASS] Kokoro: {len(data) / sr:.2f}s @ {sr}Hz in {time.time() - t0:.2f}s")
    assert os.path.exists(res) and len(data) > 0


if __name__ == "__main__":
    test_edge_tts_benchmark()
    test_kokoro_benchmark()
    test_vieneu_vietnamese_benchmark(cpu_only=True)
