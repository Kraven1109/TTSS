"""
TTSS - Text-to-Speech for ComfyUI
Modular TTS engine architecture supporting multiple backends.
"""

from .constants import TTS_ENGINES
from .manager import MODEL_MANAGER, ModelManager
from .utils import get_paths, sanitize_text, smart_split_text

__all__ = [
    "MODEL_MANAGER",
    "TTS_ENGINES",
    "ModelManager",
    "get_paths",
    "sanitize_text",
    "smart_split_text",
]
