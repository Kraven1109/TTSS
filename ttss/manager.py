"""
TTSS Model Manager - Thread-safe model caching, dynamic local checkpoint resolution, and VRAM cleanup.
"""

from __future__ import annotations

import gc
import os
import threading
from typing import Any


class ModelManager:
    """Manage loaded model instances with caching and cleanup helpers."""

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self.keep_models_default: bool = False

    def _lock(self, key: str) -> threading.Lock:
        if key not in self._locks:
            self._locks[key] = threading.Lock()
        return self._locks[key]

    def _cleanup_gpu(self) -> None:
        """Force GPU memory cleanup."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # =========================================================================
    # Kokoro (ONNX)
    # =========================================================================
    def get_kokoro(self, model_path: str, voices_path: str) -> Any:
        key = f"kokoro:{model_path}:{voices_path}"
        with self._lock(key):
            if key not in self._cache:
                from kokoro_onnx import Kokoro

                self._cache[key] = Kokoro(model_path, voices_path)
            return self._cache[key]

    def unload_kokoro(self, model_path: str, voices_path: str) -> None:
        key = f"kokoro:{model_path}:{voices_path}"
        with self._lock(key):
            if key in self._cache:
                del self._cache[key]
                self._cleanup_gpu()

    # =========================================================================
    # VieNeu-TTS (v3 Turbo 48kHz GPU/ONNX & v3 Nano 24kHz CPU/ONNX)
    # =========================================================================
    def get_vieneu(
        self,
        model_variant: str = "VieNeu-v3-Turbo (48kHz — Auto GPU/CPU)",
        device: str = "auto",
    ) -> Any:
        from .constants import VIENEU_MODELS

        cfg = VIENEU_MODELS.get(model_variant)
        if cfg is None:
            lower = model_variant.lower()
            if "nano" in lower:
                cfg = {"mode": "v3nano", "backend": "onnx", "device": "cpu"}
            elif "cpu" in lower or "onnx" in lower:
                cfg = {"mode": "v3turbo", "backend": "onnx", "device": "cpu"}
            else:
                cfg = {"mode": "v3turbo", "backend": "auto", "device": device}

        mode = cfg["mode"]
        backend = cfg["backend"]
        eff_device = cfg["device"] if cfg["device"] != "auto" else device

        key = f"vieneu:{mode}:{backend}:{eff_device}"
        with self._lock(key):
            if key not in self._cache:
                # Disable CUDA-graph fused frame path by default for PyTorch 2.14+ / Transformers 5.x stability
                os.environ.setdefault("VIENEU_FUSED_FRAME", "0")
                from vieneu import Vieneu  # type: ignore[import-not-found]

                if mode == "v3nano":
                    model_instance = Vieneu(mode="v3nano")
                else:
                    model_instance = Vieneu(mode="v3turbo", device=eff_device, backend=backend)
                self._cache[key] = model_instance
            return self._cache[key]

    def unload_vieneu(self, model_variant: str | None = None) -> None:
        keys = [k for k in list(self._cache.keys()) if k.startswith("vieneu:")]
        for key in keys:
            with self._lock(key):
                if key in self._cache:
                    del self._cache[key]
        if keys:
            self._cleanup_gpu()

    # =========================================================================
    # CosyVoice (v2 / v3 — prefers local checkpoints before HuggingFace download)
    # =========================================================================
    def get_cosyvoice(
        self,
        model_dir_or_id: str,
        precision: str = "fp32",
        tts_models_path: str | None = None,
    ) -> Any:
        from .constants import COSYVOICE_DEFAULT_MODELS
        from .utils import discover_cosyvoice_models, get_engine_models_dir, resolve_engine_import

        resolve_engine_import("cosyvoice.cli.cosyvoice", ["comfyui_fl-cosyvoice3", "ComfyUI-CosyVoice"])

        # 1. Resolve local checkpoint first (prevents accidental multi-GB HF re-downloads)
        target_path = model_dir_or_id
        local_models = discover_cosyvoice_models(tts_models_path)
        if not os.path.exists(target_path):
            basename = os.path.basename(model_dir_or_id.rstrip("/\\"))
            if model_dir_or_id in local_models:
                target_path = local_models[model_dir_or_id]
            elif basename in local_models:
                target_path = local_models[basename]
            else:
                # Match case-insensitively or by prefix (e.g. Fun-CosyVoice3-0.5B-2512 -> Fun-CosyVoice3-0.5B)
                for local_name, local_path in local_models.items():
                    if local_name.lower() in model_dir_or_id.lower() or model_dir_or_id.lower() in local_name.lower():
                        target_path = local_path
                        break

        key = f"cosyvoice:{target_path}:{precision}"
        with self._lock(key):
            if key not in self._cache:
                if not os.path.exists(target_path):
                    hf_id = COSYVOICE_DEFAULT_MODELS.get(model_dir_or_id, model_dir_or_id)
                    if hf_id.startswith("iic/"):
                        hf_id = hf_id.replace("iic/", "FunAudioLLM/")
                    elif "/" not in hf_id:
                        hf_id = f"FunAudioLLM/{hf_id}"

                    from huggingface_hub import snapshot_download

                    models_root = (
                        os.path.join(tts_models_path, "CosyVoice")
                        if tts_models_path
                        else get_engine_models_dir("CosyVoice")
                    )
                    os.makedirs(models_root, exist_ok=True)
                    local_dir = os.path.join(models_root, os.path.basename(hf_id))
                    if not os.path.exists(local_dir) or not os.listdir(local_dir):
                        print(f"[TTSS] Downloading {hf_id} from HuggingFace Hub to {local_dir}...")
                        snapshot_download(
                            repo_id=hf_id,
                            local_dir=local_dir,
                            ignore_patterns=["*.zip", "*estimator*.onnx", "*.plan*"],
                        )
                    target_path = local_dir

                def _has_valid_cosyvoice_weights(directory_path: str) -> bool:
                    has_yaml = any(
                        os.path.exists(os.path.join(directory_path, cfg))
                        for cfg in ("cosyvoice.yaml", "cosyvoice2.yaml", "cosyvoice3.yaml")
                    )
                    has_weights = any(
                        os.path.exists(os.path.join(directory_path, w))
                        for w in ("llm.pt", "llm.rl.pt", "flow.pt", "model.safetensors")
                    )
                    return has_yaml and has_weights

                if not _has_valid_cosyvoice_weights(target_path):
                    found_sub = False
                    if os.path.isdir(target_path):
                        for sub in os.listdir(target_path):
                            sub_dir = os.path.join(target_path, sub)
                            if os.path.isdir(sub_dir) and _has_valid_cosyvoice_weights(sub_dir):
                                target_path = sub_dir
                                found_sub = True
                                break
                    if not found_sub:
                        raise RuntimeError(
                            f"[TTSS] CosyVoice checkpoint at '{target_path}' is incomplete "
                            "(missing cosyvoice*.yaml or llm.pt/flow.pt)."
                        )

                from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore[import-not-found]

                model = AutoModel(model_dir=target_path)

                import torch

                if "fp8" in precision.lower() and hasattr(model, "model") and hasattr(torch, "float8_e4m3fn"):
                    try:
                        model.model.to(dtype=torch.float8_e4m3fn)
                    except Exception as e:
                        print(f"[TTSS] CosyVoice FP8 fallback: {e}")

                self._cache[key] = model
            return self._cache[key]

    def unload_cosyvoice(self, model_dir_or_id: str | None = None) -> None:
        keys = [
            k
            for k in list(self._cache.keys())
            if k.startswith("cosyvoice:") and (model_dir_or_id is None or model_dir_or_id in k)
        ]
        for key in keys:
            with self._lock(key):
                if key in self._cache:
                    del self._cache[key]
        if keys:
            self._cleanup_gpu()

    # =========================================================================
    # Seed-VC (v2 ASTRAL+CFM+AR SoTA & v1 Classic DiT)
    # =========================================================================
    def get_seed_vc(self, tts_models_path: str | None = None, device: str | None = None) -> Any:
        key = f"seed_vc_v1:{tts_models_path or 'default'}:{device or 'auto'}"
        with self._lock(key):
            if key not in self._cache:
                from .vendor.seed_vc.seedvcnode import SeedVCWrapper

                self._cache[key] = SeedVCWrapper(device=device, tts_models_dir=tts_models_path)
            return self._cache[key]

    def get_seed_vc_v2(self, tts_models_path: str | None = None, device: str | None = None) -> Any:
        key = f"seed_vc_v2:{tts_models_path or 'default'}:{device or 'auto'}"
        with self._lock(key):
            if key not in self._cache:
                import sys

                import torch
                import yaml
                from hydra.utils import instantiate
                from omegaconf import DictConfig

                seed_vc_vendor_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "seed_vc")
                if seed_vc_vendor_dir not in sys.path:
                    sys.path.insert(0, seed_vc_vendor_dir)

                if not tts_models_path:
                    from .utils import get_paths

                    _, _, tts_models_path, *_ = get_paths()

                seedvc_models_dir = os.path.join(tts_models_path, "Seed-VC")
                cfg_path = os.path.join(seed_vc_vendor_dir, "configs", "v2", "vc_wrapper.yaml")
                with open(cfg_path, encoding="utf-8") as f:
                    cfg = DictConfig(yaml.safe_load(f))

                dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
                dtype = torch.float16 if dev.type == "cuda" else torch.float32

                vc_wrapper = instantiate(cfg)
                vc_wrapper.load_checkpoints(
                    cfm_checkpoint_path=os.path.join(seedvc_models_dir, "v2", "cfm_small.pth"),
                    ar_checkpoint_path=os.path.join(seedvc_models_dir, "v2", "ar_base.pth"),
                    local_seedvc_dir=seedvc_models_dir,
                )
                vc_wrapper.to(dev)
                vc_wrapper.eval()
                vc_wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=dtype, device=dev)
                self._cache[key] = vc_wrapper
            return self._cache[key]

    def unload_seed_vc(self) -> None:
        keys = [k for k in list(self._cache.keys()) if k.startswith("seed_vc")]
        for key in keys:
            with self._lock(key):
                if key in self._cache:
                    del self._cache[key]
        if keys:
            self._cleanup_gpu()

    # =========================================================================
    # General
    # =========================================================================
    def clear_all(self) -> None:
        """Clear all cached models and free resources."""
        for key in list(self._cache.keys()):
            try:
                del self._cache[key]
            except Exception:
                pass
        self._cleanup_gpu()


# Global ModelManager instance
MODEL_MANAGER = ModelManager()
