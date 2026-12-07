"""Verification Test Suite for active Speech-to-Speech (STS / Voice Conversion) Engines (Seed-VC, CosyVoice VC)."""

from __future__ import annotations

import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttss.sts_engines.cosyvoice_vc_engine import CosyVoiceVCEngine
from ttss.sts_engines.seed_vc_engine import SeedVCEngine
from ttss.utils import get_paths


def run_sts_verification_suite() -> int:
    print("=" * 80)
    print("Speech-to-Speech (STS / Voice Conversion) Verification Test Suite")
    print("=" * 80)

    _, _, models_path, *_ = get_paths()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sample_path = os.path.join(root_dir, "voice_samples", "sample_ref.wav")
    if not os.path.exists(sample_path):
        print(f"[!] Sample audio not found at {sample_path}")
        return 1

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sts_test_outputs")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    engines = [
        ("Seed-VC", SeedVCEngine(models_path=models_path), "whisper_small_wavenet"),
        ("CosyVoice VC", CosyVoiceVCEngine(models_path=models_path), "CosyVoice2-0.5B"),
    ]

    failures = 0
    for name, engine, default_model in engines:
        if not engine.is_available():
            print(f"[SKIP] {name}: {engine.get_dependency_error()}")
            continue
        out_file = os.path.join(out_dir, f"converted_{name.lower().replace(' ', '_')}.wav")
        t0 = time.time()
        try:
            engine.convert(
                source_audio=sample_path,
                reference_audio=sample_path,
                output_file=out_file,
                model=default_model,
                preset=default_model,
                speed=1.0,
            )
            dur = time.time() - t0
            assert os.path.exists(out_file) and os.path.getsize(out_file) > 500
            print(f"[PASS] {name}: {os.path.getsize(out_file) / 1024:.1f} KB in {dur:.2f}s")
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failures += 1
        finally:
            engine.cleanup()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(run_sts_verification_suite())
