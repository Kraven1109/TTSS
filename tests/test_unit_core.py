"""Fast (<1s) deterministic offline unit tests for ComfyUI-TTSS core pure-logic & DSP modules.

Covers:
- ``ttss/audio_preprocess.py`` (peak headroom, numpy loudness profiler, conditional dynaudnorm, fallback)
- ``ttss/utils.py`` (path-traversal sanitization, text sanitization, smart_split_text, WAV I/O & validation)
- ``ttss/catalog_service.py`` (Tier 0-3 readiness, checkpoint discovery, Edge voice grouping, dedup)
- ``nodes_audio_dsp.py`` (TTSSSaveAudio traversal/subfolders/headroom, TTSSPreviewAudio, TTSSCombineAudio)
- ``ttss/engines/edge_tts_engine.py`` (_build_communicate, _try_upgrade_edge_tts_once, _synth_threaded 403/chunking)
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import ttss.audio_preprocess as ap
import ttss.catalog_service as cat_svc
import ttss.engines.edge_tts_engine as edge_mod
import ttss.utils as ttss_utils


def _sine_wav(sr: int = 16000, duration_s: float = 1.0, amp: float = 0.25, channels: int = 1) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    mono = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    if channels == 1:
        return mono
    return np.stack([mono, mono * 0.8], axis=0)


# ── 1. ttss/audio_preprocess.py ──────────────────────────────────────────────


def test_apply_peak_headroom_boundaries() -> None:
    empty = np.array([], dtype=np.float32)
    assert ap.apply_peak_headroom(empty).size == 0

    # At exact float32 threshold (0.5) -> NOT scaled (> threshold, not >=)
    at_thresh = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    out_at = ap.apply_peak_headroom(at_thresh, ceiling=0.4, threshold=0.5)
    assert np.allclose(out_at, at_thresh)

    # Above threshold -> scaled down cleanly to ceiling
    hot = np.array([0.0, 1.2, -0.6], dtype=np.float32)
    out_hot = ap.apply_peak_headroom(hot, ceiling=0.944, threshold=0.98)
    assert float(np.max(np.abs(out_hot))) == pytest.approx(0.944, abs=1e-5)
    assert float(out_hot[2]) == pytest.approx(-0.472, abs=1e-5)


def test_analyze_audio_profile_modes_and_multiblock_spread() -> None:
    # Empty & invalid sample rate
    p_empty = ap.analyze_audio_profile(np.array([], dtype=np.float32), sampling_rate=16000)
    assert (p_empty.duration_s, p_empty.p90_db, p_empty.block_spread_db) == (0.0, -120.0, 0.0)
    p_bad_sr = ap.analyze_audio_profile(_sine_wav(duration_s=0.5), sampling_rate=0)
    assert p_bad_sr.duration_s == 0.0

    # Ultra-short (<100ms) single-frame fallback
    p_short = ap.analyze_audio_profile(_sine_wav(sr=16000, duration_s=0.05, amp=0.5), sampling_rate=16000)
    assert 0.04 <= p_short.duration_s <= 0.06
    assert p_short.p90_db == p_short.p10_db and p_short.snr_db == 0.0

    # Stereo downmix (both [C, N] and [N, C] layouts)
    stereo_cf = _sine_wav(sr=16000, duration_s=1.0, amp=0.3, channels=2)
    p_cf = ap.analyze_audio_profile(stereo_cf, sampling_rate=16000)
    p_cl = ap.analyze_audio_profile(stereo_cf.T, sampling_rate=16000)
    assert p_cf.p90_db == pytest.approx(p_cl.p90_db, abs=0.2)

    # Multi-block (>=30s) uneven levels: block 1 loud (-10 dBFS), block 2 quiet (-28 dBFS), block 3 silence
    sr = 16000
    loud_blk = _sine_wav(sr=sr, duration_s=15.0, amp=0.45)
    quiet_blk = _sine_wav(sr=sr, duration_s=15.0, amp=0.05)
    silent_blk = np.zeros(int(sr * 5.0), dtype=np.float32)
    uneven = np.concatenate([loud_blk, quiet_blk, silent_blk])
    p_uneven = ap.analyze_audio_profile(uneven, sampling_rate=sr)
    assert p_uneven.duration_s == 35.0
    assert p_uneven.block_spread_db >= 15.0
    assert p_uneven.block_p90_min_db < -22.0


def test_decide_preprocessing_all_branches() -> None:
    clean_prof = ap.AudioProfile(3.0, -45.0, -24.0, -14.0, 31.0, -14.0, -14.0, 0.0)
    assert not ap.decide_preprocessing(clean_prof, mode="off").should_normalize
    assert ap.decide_preprocessing(clean_prof, mode="off").reason == "disabled"
    assert not ap.decide_preprocessing(clean_prof, mode="0").should_normalize
    assert ap.decide_preprocessing(clean_prof, mode="always").should_normalize
    assert ap.decide_preprocessing(clean_prof, mode="always").reason == "forced"
    assert ap.decide_preprocessing(clean_prof, mode="1").should_normalize

    # Near-silent / too short
    short_prof = ap.AudioProfile(0.3, -20.0, -20.0, -20.0, 0.0, -20.0, -20.0, 0.0)
    assert ap.decide_preprocessing(short_prof, mode="auto").reason == "near-silent"
    silent_prof = ap.AudioProfile(3.0, -90.0, -80.0, -70.0, 20.0, -70.0, -70.0, 0.0)
    assert ap.decide_preprocessing(silent_prof, mode="auto").reason == "near-silent"

    # Loud uniform music guard
    music_prof = ap.AudioProfile(10.0, -16.0, -14.0, -12.0, 4.0, -13.0, -11.0, 2.0)
    dec_music = ap.decide_preprocessing(music_prof, mode="auto")
    assert not dec_music.should_normalize and dec_music.reason == "loud-uniform"

    # Quiet speech trigger
    quiet_prof = ap.AudioProfile(5.0, -60.0, -35.0, -25.0, 35.0, -25.0, -25.0, 0.0)
    dec_quiet = ap.decide_preprocessing(quiet_prof, mode="auto")
    assert dec_quiet.should_normalize and "quiet speech" in dec_quiet.reason

    # Uneven levels trigger
    uneven_prof = ap.AudioProfile(30.0, -50.0, -22.0, -15.0, 35.0, -26.0, -12.0, 14.0)
    dec_uneven = ap.decide_preprocessing(uneven_prof, mode="auto")
    assert dec_uneven.should_normalize and "uneven levels" in dec_uneven.reason

    # Clean normal
    dec_clean = ap.decide_preprocessing(clean_prof, mode="auto")
    assert not dec_clean.should_normalize and dec_clean.reason == "clean-normal"


def test_preprocess_reference_waveform_clean_quiet_and_fallback() -> None:
    sr = 24000
    # Clean-normal 3D tensor [1, 1, N] -> skips ffmpeg, keeps shape, applies headroom
    clean = torch.from_numpy(_sine_wav(sr=sr, duration_s=1.0, amp=1.1)).unsqueeze(0).unsqueeze(0)
    # Add silence half so snr > 10 (not loud-uniform)
    clean_speech = torch.cat([torch.zeros((1, 1, sr // 2)), clean], dim=-1)
    with patch.object(ap, "_run_ffmpeg_pipe_filter") as mock_ff:
        out_wf, dec = ap.preprocess_reference_waveform(clean_speech, sr, mode="auto")
    mock_ff.assert_not_called()
    assert not dec.should_normalize
    assert out_wf.shape == clean_speech.shape
    assert float(out_wf.abs().max()) <= 0.945

    # Quiet sample with missing ffmpeg -> fallback peak-normalizes cleanly to ~-1 dBFS (0.891)
    quiet = torch.from_numpy(_sine_wav(sr=sr, duration_s=1.0, amp=0.02)).unsqueeze(0)
    with patch.object(ap, "_run_ffmpeg_pipe_filter", return_value=None):
        out_q, dec_q = ap.preprocess_reference_waveform(quiet, sr, mode="auto")
    assert dec_q.should_normalize
    assert out_q.shape == quiet.shape
    assert 0.85 <= float(out_q.abs().max()) <= 0.945

    # Quiet sample with mocked ffmpeg success -> returns filtered output
    fake_filtered = np.full((1, sr), 0.5, dtype=np.float32)
    with patch.object(ap, "_run_ffmpeg_pipe_filter", return_value=fake_filtered):
        out_f, _ = ap.preprocess_reference_waveform(quiet, sr, mode="always")
    assert float(out_f.abs().max()) == pytest.approx(0.5, abs=1e-4)

    # _run_ffmpeg_pipe_filter handles missing ffmpeg binary cleanly
    with patch("shutil.which", return_value=None):
        assert ap._run_ffmpeg_pipe_filter(np.zeros((1, 100), dtype=np.float32), 16000, "highpass=f=80") is None


# ── 2. ttss/utils.py ─────────────────────────────────────────────────────────


def test_sanitize_output_audio_path_security_and_subfolders(tmp_path: Path) -> None:
    out_dir = str(tmp_path)

    # Path traversal stripped strictly inside output_dir
    p_trav, sub_trav = ttss_utils.sanitize_output_audio_path(
        out_dir, "../../outside_secret", fmt="wav", add_timestamp=False
    )
    assert Path(p_trav).resolve().is_relative_to(tmp_path.resolve())
    assert Path(p_trav).name == "outside_secret.wav"
    assert sub_trav == ""

    # Absolute POSIX and Windows drive paths cannot escape output_dir
    p_abs, _ = ttss_utils.sanitize_output_audio_path(out_dir, "/etc/evil", fmt="flac", add_timestamp=False)
    assert Path(p_abs).resolve().is_relative_to(tmp_path.resolve())
    assert Path(p_abs).name == "evil.flac"
    p_win, _ = ttss_utils.sanitize_output_audio_path(out_dir, r"C:\Windows\secret.wav", fmt="wav", add_timestamp=False)
    assert Path(p_win).resolve().is_relative_to(tmp_path.resolve())
    assert Path(p_win).name == "secret.wav"

    # Safe relative subfolder preserved for batch manifests (e.g. "el1/scene_01")
    p_sub, sub = ttss_utils.sanitize_output_audio_path(out_dir, "el1/scene_01", fmt="wav", add_timestamp=False)
    assert Path(p_sub) == (tmp_path / "el1" / "scene_01.wav").resolve()
    assert sub == "el1"

    # Duplicate extension stripped before timestamp (no "voice.wav_123.wav")
    p_ts, _ = ttss_utils.sanitize_output_audio_path(
        out_dir, "voice.wav", fmt="wav", add_timestamp=True, timestamp=1700000000
    )
    assert Path(p_ts).name == "voice_1700000000.wav"

    # Empty / dot-only filename falls back to "output"
    p_dot, _ = ttss_utils.sanitize_output_audio_path(out_dir, "../..", fmt="mp3", add_timestamp=False)
    assert Path(p_dot).name == "output.mp3"


def test_text_sanitization_and_smart_split() -> None:
    assert ttss_utils.sanitize_text("", "edge-tts") == ""
    assert ttss_utils.sanitize_text("  Hello <laugh> \"world\" 'ok'  ", "edge-tts") == "Hello world ok"
    assert ttss_utils.sanitize_text("Hello <sigh> 'world'", "kokoro") == "Hello 'world'"
    assert ttss_utils.sanitize_text("Keep <laugh> tag", "vieneu") == "Keep <laugh> tag"
    assert ttss_utils.strip_emotion_tags("A <giggle> B <deep_sigh> C") == "A B C"

    # Short text stays single chunk
    assert ttss_utils.smart_split_text("Short text.", max_chars=100) == ["Short text."]

    # Abbreviation protection + multi-sentence grouping
    text = "Dr. Smith went to the U.S. lab. He tested Mrs. Lee's model! Did it work? Yes it did."
    chunks = ttss_utils.smart_split_text(text, max_chars=45)
    assert len(chunks) >= 2
    assert any("Dr. Smith" in c and "U.S." in c for c in chunks)
    assert all(len(c) <= 60 for c in chunks)

    # Long single sentence split at clause boundaries
    long_sent = "Clause one is fairly long here, clause two continues onward; clause three finishes cleanly."
    sub = ttss_utils._split_long_sentence(long_sent, max_chars=35)
    assert len(sub) >= 2
    assert "Clause one" in sub[0]


def test_audio_io_roundtrip_validation_and_error_registry(tmp_path: Path) -> None:
    sr = 16000
    stereo = _sine_wav(sr=sr, duration_s=0.25, amp=0.4, channels=2)
    wav_file = tmp_path / "stereo.wav"
    sf.write(str(wav_file), stereo.T, sr)

    wf, got_sr = ttss_utils.load_audio_waveform(str(wav_file), mono=False, return_numpy=False)
    assert got_sr == sr and wf.shape == (2, sr // 4)

    wf_mono, _ = ttss_utils.load_audio_waveform(str(wav_file), mono=True, return_numpy=False)
    assert wf_mono.shape == (1, sr // 4)

    # create_comfy_audio_output emits 3D [1, C, N]
    audio_dict, out_p = ttss_utils.create_comfy_audio_output(str(wav_file))
    assert out_p == str(wav_file)
    assert audio_dict["sample_rate"] == sr
    assert audio_dict["waveform"].shape == (1, 2, sr // 4)

    # resolve_audio_input from dict writes WAV to scratch_dir
    resolved = ttss_utils.resolve_audio_input(audio_dict, scratch_dir=str(tmp_path / "scratch"))
    assert Path(resolved).is_file()

    # validate_and_resolve_audio required vs optional & invalid types
    assert ttss_utils.validate_and_resolve_audio(None, required=False) is None
    with pytest.raises(ValueError, match="Missing required"):
        ttss_utils.validate_and_resolve_audio(None, required=True)
    with pytest.raises(ValueError, match="Failed to process"):
        ttss_utils.validate_and_resolve_audio(12345, required=True)
    assert ttss_utils.validate_and_resolve_audio(str(tmp_path / "nope.wav"), required=False) is None
    with pytest.raises(FileNotFoundError):
        ttss_utils.validate_and_resolve_audio(str(tmp_path / "nope.wav"), required=True)

    # Import error registry + CosyVoice checkpoint discovery
    ttss_utils.record_engine_import_error("pkg_x", "missing x", engine_key="eng_x")
    assert ttss_utils.get_engine_import_error("pkg_x") == "missing x"
    assert ttss_utils.get_engine_import_error("eng_x") == "missing x"
    ckpt_dir = tmp_path / "CosyVoice" / "CosyVoice2-0.5B"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "cosyvoice2.yaml").write_text("ok: 1\n", encoding="utf-8")
    assert ttss_utils.discover_cosyvoice_models(str(tmp_path)) == {}  # missing weights
    (ckpt_dir / "llm.pt").write_bytes(b"weights")
    discovered = ttss_utils.discover_cosyvoice_models(str(tmp_path))
    assert "CosyVoice2-0.5B" in discovered


# ── 3. ttss/catalog_service.py ───────────────────────────────────────────────


def test_catalog_service_tiers_voice_grouping_and_adapter_isolation(tmp_path: Path) -> None:
    assert cat_svc._dedupe(["a", "b", "a", "", "c", "b"]) == ["a", "b", "c"]

    grouped = cat_svc._group_edge_voices_by_language(["vi-VN-HoaiMyNeural", "en-US-AriaNeural", "ja-JP-NanamiNeural"])
    assert grouped["Vietnamese (vi-VN)"] == ["vi-VN-HoaiMyNeural"]
    assert grouped["English (en-US/GB/AU)"] == ["en-US-AriaNeural"]
    assert grouped["Japanese (ja-JP)"] == ["ja-JP-NanamiNeural"]
    assert len(grouped["All Languages"]) == 3

    # Safe adapter catches broken loader without crashing startup
    broken = cat_svc._safe_load_adapter(
        "broken_eng", lambda _m: (_ for _ in ()).throw(RuntimeError("boom")), str(tmp_path)
    )
    assert not broken.is_available()
    assert "boom" in broken.get_dependency_error()

    # Tier 0-3 status evaluation
    unavail = cat_svc._DummyUnavailableEngine("x", "no pkg")
    st_miss, err_miss = cat_svc.evaluate_engine_status("kokoro", unavail, str(tmp_path))
    assert st_miss == "missing_dependencies" and err_miss == "no pkg"

    avail_adapter = types.SimpleNamespace(is_available=lambda: True, get_dependency_error=lambda: None)
    assert cat_svc.evaluate_engine_status("edge-tts", avail_adapter, str(tmp_path)) == ("installed", None)
    assert cat_svc.evaluate_engine_status("seed_vc", avail_adapter, str(tmp_path)) == ("downloadable", None)
    assert cat_svc.evaluate_engine_status("custom_manual", avail_adapter, str(tmp_path)) == (
        "manual_setup_required",
        None,
    )

    # Seed-VC checkpoint on disk promotes status to "installed"
    seed_dir = tmp_path / "Seed-VC"
    seed_dir.mkdir()
    (seed_dir / "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth").write_bytes(b"ckpt")
    assert cat_svc._has_valid_disk_checkpoint("seed_vc", str(tmp_path)) is True
    assert cat_svc.evaluate_engine_status("seed_vc", avail_adapter, str(tmp_path)) == ("installed", None)


# ── 4. nodes_audio_dsp.py ────────────────────────────────────────────────────


def test_nodes_audio_dsp_save_preview_and_combine(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    temp_dir = tmp_path / "temp"
    out_dir.mkdir()
    temp_dir.mkdir()

    fake_fp = types.SimpleNamespace(
        get_output_directory=lambda: str(out_dir),
        get_temp_directory=lambda: str(temp_dir),
        get_input_directory=lambda: str(tmp_path),
        models_dir=str(tmp_path / "models"),
        get_annotated_filepath=lambda x: x,
    )
    with patch.dict(sys.modules, {"folder_paths": fake_fp}):
        import importlib

        import nodes_audio_dsp as dsp

        importlib.reload(dsp)

        # Create a hot clipping WAV to test headroom + traversal sanitization
        sr = 16000
        src_wav = temp_dir / "clip.wav"
        hot_sig = _sine_wav(sr=sr, duration_s=0.2, amp=1.0)
        sf.write(str(src_wav), hot_sig, sr)

        saver = dsp.TTSSSaveAudio()
        res_trav = saver.save_audio(str(src_wav), filename="../../pwned.wav", format="wav", add_timestamp=False)
        saved_path = Path(res_trav["result"][0]).resolve()
        assert saved_path.is_relative_to(out_dir.resolve())
        assert saved_path.name == "pwned.wav"
        assert res_trav["ui"]["audio"][0] == {"filename": "pwned.wav", "subfolder": "", "type": "output"}
        data_read, _ = sf.read(str(saved_path))
        assert float(np.max(np.abs(data_read))) <= 0.945

        # Safe subfolder
        res_sub = saver.save_audio(str(src_wav), filename="el1/scene_01", format="wav", add_timestamp=False)
        assert res_sub["ui"]["audio"][0]["subfolder"] == "el1"
        assert (out_dir / "el1" / "scene_01.wav").is_file()

        # Preview temp vs output classification
        prev = dsp.TTSSPreviewAudio()
        p_temp = prev.preview(str(src_wav))
        assert p_temp["ui"]["audio"][0]["type"] == "temp"
        p_out = prev.preview(str(out_dir / "el1" / "scene_01.wav"))
        assert p_out["ui"]["audio"][0] == {"filename": "scene_01.wav", "subfolder": "el1", "type": "output"}

        # Combine 2 audio streams with 100ms gap
        combiner = dsp.TTSSCombineAudio()
        with patch.object(dsp, "get_paths", return_value=(str(tmp_path), str(out_dir), "", "", "", "", "", "")):
            comb_audio, comb_path = combiner.combine_audio(str(src_wav), str(src_wav), gap_ms=100)
        assert Path(comb_path).is_file()
        assert comb_audio["sample_rate"] == 22050
        # 2 * 0.2s + 0.1s = 0.5s at 22050 Hz (~11025 samples)
        assert 10800 <= comb_audio["waveform"].shape[-1] <= 11250


# ── 5. ttss/engines/edge_tts_engine.py ───────────────────────────────────────


def test_edge_tts_build_communicate_upgrade_once_and_403_retry(tmp_path: Path) -> None:
    eng = edge_mod.EdgeTTSEngine(cache_dir=str(tmp_path))

    # _build_communicate forwards optional retry kwargs only when supported by signature
    class _FakeCommNew:
        def __init__(self, text: str, voice: str, rate: str = "+0%", max_retries: int = 1, retry_delay: float = 0.5):
            self.args = (text, voice, rate, max_retries, retry_delay)

    class _FakeCommOld:
        def __init__(self, text: str, voice: str):
            self.args = (text, voice)

    c_new = eng._build_communicate(types.SimpleNamespace(Communicate=_FakeCommNew), "hi", "v1", "+20%")
    assert c_new.args == ("hi", "v1", "+20%", 3, 1.5)
    c_old = eng._build_communicate(types.SimpleNamespace(Communicate=_FakeCommOld), "hi", "v1", None)
    assert c_old.args == ("hi", "v1")

    # _try_upgrade_edge_tts_once runs at most once even on repeated calls
    edge_mod._EDGE_TTS_AUTO_UPGRADED = False
    fake_run = MagicMock(return_value=types.SimpleNamespace(returncode=0))
    with patch("subprocess.run", fake_run), patch("shutil.which", return_value="/usr/bin/uv"):
        assert edge_mod._try_upgrade_edge_tts_once(timeout=5.0) is True
        assert edge_mod._try_upgrade_edge_tts_once(timeout=5.0) is False
    assert fake_run.call_count == 1

    # _synth_threaded recovers after HTTP 403 via fail-open upgrade
    attempts = {"n": 0}

    class _FlakyComm:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def stream(self):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("403 Invalid response status")
            yield {"type": "WordBoundary", "data": b"ignored"}
            yield {"type": "audio", "data": b"MP3DATA"}

    out_mp3 = tmp_path / "edge_out.mp3"
    fake_edge_mod = types.SimpleNamespace(Communicate=_FlakyComm)
    with (
        patch.dict(sys.modules, {"edge_tts": fake_edge_mod}),
        patch.object(edge_mod, "_try_upgrade_edge_tts_once", return_value=True) as mock_upg,
        patch("time.sleep", lambda _s: None),
    ):
        eng._synth_threaded("Hello test", str(out_mp3), "vi-VN-HoaiMyNeural", speed=1.25)
    assert mock_upg.call_count == 1
    assert out_mp3.read_bytes() == b"MP3DATA"
