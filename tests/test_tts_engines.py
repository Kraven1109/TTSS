"""CPU-safe and active engine verification suite for ComfyUI-TTSS TTS engines."""

from __future__ import annotations

import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ttss.catalog_service import build_engine_catalog
from ttss.engines.cosyvoice_engine import CosyVoiceEngine
from ttss.engines.edge_tts_engine import EdgeTTSEngine
from ttss.engines.kokoro_engine import KokoroEngine
from ttss.engines.vieneu_engine import VieNeuEngine
from ttss.utils import get_paths


def test_catalog_and_adapters() -> None:
    _, _, models_dir, *_ = get_paths()
    cat = build_engine_catalog(models_dir)
    assert cat["tts_engines"] == ["edge-tts", "vieneu", "kokoro", "cosyvoice"]
    assert cat["sts_engines"] == ["seed_vc", "cosyvoice_vc"]
    for eid in cat["tts_engines"] + cat["sts_engines"]:
        assert eid in cat["engines"]
        assert cat["engines"][eid]["status"] in (
            "installed",
            "downloadable",
            "missing_dependencies",
            "manual_setup_required",
        )

    assert EdgeTTSEngine(models_dir).is_available()
    assert KokoroEngine(models_dir).is_available()
    assert VieNeuEngine(models_dir).is_available()
    assert CosyVoiceEngine(models_dir).is_available()


def test_edge_and_kokoro_synthesis() -> None:
    _, _, models_dir, *_ = get_paths()
    out_dir = os.path.join(ROOT_DIR, "_scratch", "test_outputs")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    edge_out = os.path.join(out_dir, "edge_vi_test.wav")
    EdgeTTSEngine(models_dir).synthesize(
        text="Xin chào, đây là kiểm thử tổng hợp giọng nói tiếng Việt.",
        output_file=edge_out,
        voice="vi-VN-NamMinhNeural",
    )
    assert os.path.exists(edge_out) and os.path.getsize(edge_out) > 1000
    print(f"[PASS] edge-tts ({os.path.getsize(edge_out)} bytes in {time.time() - t0:.2f}s)")

    t0 = time.time()
    kokoro_out = os.path.join(out_dir, "kokoro_en_test.wav")
    KokoroEngine(models_dir).synthesize(
        text="Hello, this is a fast local Kokoro ONNX verification test.",
        output_file=kokoro_out,
        voice="af_heart",
    )
    assert os.path.exists(kokoro_out) and os.path.getsize(kokoro_out) > 1000
    print(f"[PASS] kokoro ({os.path.getsize(kokoro_out)} bytes in {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    test_catalog_and_adapters()
    test_edge_and_kokoro_synthesis()
    print("ALL ACTIVE CPU-SAFE TTS TESTS PASSED!")
