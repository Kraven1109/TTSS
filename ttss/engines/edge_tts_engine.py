"""
Edge-TTS Engine - Microsoft Edge TTS (online, free, 550+ voices).
"""

import json
import os
import shutil
import subprocess
import threading
import time

from . import TTSEngine


class EdgeTTSEngine(TTSEngine):
    """Microsoft Edge TTS engine using edge-tts package."""

    name = "edge-tts"
    supports_voice_cloning = False
    supports_emotion_tags = False
    supports_streaming = False
    requires_gpu = False

    def __init__(self, cache_dir: str = ""):
        if not cache_dir:
            try:
                import folder_paths
                cache_dir = folder_paths.get_temp_directory()
            except Exception:
                cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "comfyui_ttss")
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except Exception:
            pass
        self.cache_dir = cache_dir
        self._voices_cache: list[str] | None = None
        self._cache_file = os.path.join(cache_dir, "edge_voices_cache.json")

    def _get_cli_path(self) -> str:
        """Find edge-tts CLI executable across Linux (bin/) and Windows (Scripts/)."""
        found = shutil.which("edge-tts")
        if found:
            return found

        import sys

        python_dir = os.path.dirname(sys.executable)
        candidates = [
            os.path.join(python_dir, "edge-tts"),
            os.path.join(python_dir, "edge-tts.exe"),
            os.path.join(python_dir, "Scripts", "edge-tts.exe"),
            os.path.join(python_dir, "Scripts", "edge-tts"),
        ]
        for edge_path in candidates:
            if os.path.exists(edge_path):
                return edge_path

        return "edge-tts"

    def is_available(self) -> bool:
        """Check if edge-tts is installed."""
        try:
            import edge_tts
            return True
        except ImportError as e:
            from ..utils import record_engine_import_error
            record_engine_import_error(self.name, f"ImportError: {e!s}", engine_key=self.name)
            return False

    def get_voices(self) -> list[str]:
        """Get available Edge TTS voices (cached)."""
        # Return cached if exists and fresh (7 days)
        stale_voices: list[str] | None = None
        if os.path.exists(self._cache_file):
            try:
                with open(self._cache_file, encoding='utf-8') as f:
                    cache = json.load(f)
                cached_list = cache.get('voices')
                if isinstance(cached_list, list) and cached_list:
                    if time.time() - cache.get('timestamp', 0) < 7 * 86400:
                        return cached_list
                    stale_voices = cached_list
            except Exception:
                pass

        # Fetch via native Python API first (works without PATH/subprocess quirks)
        voices: list[str] = []
        try:
            import asyncio

            import edge_tts

            result_holder: dict[str, object] = {}

            def _fetch() -> None:
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    raw = loop.run_until_complete(edge_tts.list_voices())
                    loop.close()
                    result_holder["voices"] = sorted(
                        v["ShortName"] for v in raw if isinstance(v, dict) and v.get("ShortName")
                    )
                except Exception as exc:
                    result_holder["error"] = exc

            t = threading.Thread(target=_fetch)
            t.start()
            t.join(timeout=15)
            fetched = result_holder.get("voices")
            if isinstance(fetched, list) and fetched:
                voices = fetched
        except Exception:
            pass

        # Fallback: CLI
        if not voices:
            try:
                edge_tts_cmd = self._get_cli_path()
                result = subprocess.run(
                    [edge_tts_cmd, '--list-voices'],
                    capture_output=True, text=True, timeout=20
                )
                if result.returncode == 0:
                    for line in result.stdout.strip().split('\n')[2:]:
                        parts = line.split()
                        if parts and 'Neural' in parts[0]:
                            voices.append(parts[0])
            except Exception as e:
                print(f"[EdgeTTS] Error fetching voices: {e}")

        if voices:
            try:
                with open(self._cache_file, 'w', encoding='utf-8') as f:
                    json.dump({'timestamp': time.time(), 'voices': voices}, f)
            except Exception:
                pass
            return voices

        return stale_voices if stale_voices else self._default_voices()

    def _default_voices(self) -> list[str]:
        """Default fallback voices."""
        return [
            "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural",
            "en-GB-SoniaNeural", "en-AU-NatashaNeural",
            "vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural",
            "ja-JP-NanamiNeural", "ko-KR-SunHiNeural",
            "zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural",
        ]

    def synthesize(
        self,
        text: str,
        output_file: str,
        voice: str = "en-US-AriaNeural",
        speed: float = 1.0,
        **kwargs
    ) -> str:
        self._synth_threaded(text, output_file, voice, speed)
        return output_file

    def _synth_threaded(self, text: str, output_file: str, voice: str, speed: float):
        """Fallback: Run edge-tts in separate thread."""
        import asyncio

        import edge_tts

        rate_val = int((speed - 1) * 100)
        rate_str = f"+{rate_val}%" if rate_val > 0 else (f"{rate_val}%" if rate_val < 0 else None)
        result_holder = {'error': None}

        def run():
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                    async def synth():
                        kwargs = {"text": text, "voice": voice}
                        if rate_str:
                            kwargs["rate"] = rate_str
                        comm = edge_tts.Communicate(**kwargs)
                        await comm.save(output_file)

                    loop.run_until_complete(synth())
                    loop.close()
                    return
                except Exception as e:
                    last_err = e
                    if attempt < 2:
                        time.sleep(0.8 * (attempt + 1))
            result_holder['error'] = last_err

        thread = threading.Thread(target=run)
        thread.start()
        thread.join(timeout=300)

        if result_holder['error']:
            raise result_holder['error']
