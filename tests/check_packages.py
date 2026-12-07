"""Check installed packages and active TTSS engine availability."""

from __future__ import annotations

import importlib
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

PACKAGES = [
    ("edge_tts", "Edge-TTS (Cloud neural voices)"),
    ("kokoro_onnx", "Kokoro-82M (Fast ONNX offline TTS)"),
    ("vieneu", "VieNeu-TTS v3 (Native Vietnamese 48kHz + zero-shot clone)"),
    ("sea_g2p", "VieNeu Vietnamese G2P"),
    ("kaldi_native_fbank", "VieNeu acoustic features"),
    ("soundfile", "WAV/FLAC audio I/O"),
    ("av", "PyAV compressed audio loader (.m4a/.mp3)"),
    ("noisereduce", "Studio DSP spectral denoiser"),
    ("munch", "Seed-VC config loader"),
    ("hyperpyyaml", "CosyVoice YAML config loader"),
    ("torchaudio", "PyTorch audio utilities"),
]


def main() -> int:
    print("=" * 72)
    print("ComfyUI-TTSS Active Package & Engine Readiness Check")
    print("=" * 72)
    ok_count = 0
    for mod, desc in PACKAGES:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"  [OK]   {mod:20s} ({ver}) — {desc}")
            ok_count += 1
        except Exception as e:
            print(f"  [MISS] {mod:20s} — {desc} ({e})")

    print("-" * 72)
    from ttss.catalog_service import build_engine_catalog

    cat = build_engine_catalog()
    for eid, info in cat["engines"].items():
        print(
            f"  Engine {eid:14s} | status={info['status']:14s} | "
            f"models={len(info['models'])} | voices={len(info['voices'])}"
        )
    print("=" * 72)
    print(f"Packages OK: {ok_count}/{len(PACKAGES)}")
    return 0 if ok_count == len(PACKAGES) else 1


if __name__ == "__main__":
    sys.exit(main())
