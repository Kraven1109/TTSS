"""
ComfyUI-TTSS Node Registration & Dynamic Catalog HTTP API.
"""

from __future__ import annotations

try:
    from .nodes_audio_dsp import (
        TTSSCombineAudio,
        TTSSEnhanceAudio,
        TTSSLoadAudio,
        TTSSLoadSRT,
        TTSSPreviewAudio,
        TTSSSaveAudio,
    )
    from .nodes_tts import TTSSTextToSpeech
    from .nodes_voice_clone import TTSSSpeechConversion, TTSSVoiceClone
    from .ttss.catalog_service import build_engine_catalog
except ImportError:
    from nodes_audio_dsp import (
        TTSSCombineAudio,
        TTSSEnhanceAudio,
        TTSSLoadAudio,
        TTSSLoadSRT,
        TTSSPreviewAudio,
        TTSSSaveAudio,
    )
    from nodes_tts import TTSSTextToSpeech
    from nodes_voice_clone import TTSSSpeechConversion, TTSSVoiceClone
    from ttss.catalog_service import build_engine_catalog


def _register_catalog_routes() -> None:
    """Expose /ttss/catalog (and /ttss/engine_catalog alias) on ComfyUI PromptServer."""
    try:
        from aiohttp import web
        from server import PromptServer

        routes = PromptServer.instance.routes

        async def _handle_catalog(_request: web.Request) -> web.Response:
            return web.json_response(build_engine_catalog())

        if not getattr(PromptServer.instance, "_ttss_routes_registered", False):
            routes.get("/ttss/catalog")(_handle_catalog)
            routes.get("/ttss/engine_catalog")(_handle_catalog)
            PromptServer.instance._ttss_routes_registered = True
    except Exception:
        # Running outside live ComfyUI PromptServer (e.g., CLI unit tests)
        pass


_register_catalog_routes()

NODE_CLASS_MAPPINGS = {
    "TTSSTextToSpeech": TTSSTextToSpeech,
    "TTSSVoiceClone": TTSSVoiceClone,
    "TTSSSpeechConversion": TTSSSpeechConversion,
    "TTSSLoadAudio": TTSSLoadAudio,
    "TTSSLoadSRT": TTSSLoadSRT,
    "TTSSEnhanceAudio": TTSSEnhanceAudio,
    "TTSSCombineAudio": TTSSCombineAudio,
    "TTSSPreviewAudio": TTSSPreviewAudio,
    "TTSSSaveAudio": TTSSSaveAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TTSSTextToSpeech": "🗣️ TTSS Text-to-Speech",
    "TTSSVoiceClone": "🎙️ TTSS Voice Clone",
    "TTSSSpeechConversion": "🧬 TTSS Speech Conversion (STS)",
    "TTSSLoadAudio": "📥 TTSS Load Audio",
    "TTSSLoadSRT": "📄 TTSS Load SRT Subtitle",
    "TTSSEnhanceAudio": "🎚️ TTSS Enhance Audio (-1.0 dBFS Normalizer)",
    "TTSSCombineAudio": "🔀 TTSS Combine Audio",
    "TTSSPreviewAudio": "🎧 TTSS Preview Audio",
    "TTSSSaveAudio": "💾 TTSS Save Audio",
}
