"""
TTSS Engine Base - Abstract base class for TTS engines.
"""

import os
from abc import ABC, abstractmethod
from typing import Optional


class TTSEngine(ABC):
    """Abstract base class for TTS engines."""

    name: str = "base"
    supports_voice_cloning: bool = False
    supports_emotion_tags: bool = False
    supports_streaming: bool = False
    requires_gpu: bool = False

    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_file: str,
        voice: str,
        speed: float = 1.0,
        **kwargs
    ) -> str:
        """Synthesize speech from text.
        
        Args:
            text: Input text to synthesize
            output_file: Path to save output audio
            voice: Voice identifier
            speed: Speech speed multiplier (1.0 = normal)
            **kwargs: Engine-specific parameters
            
        Returns:
            Path to output audio file
        """
        pass

    @abstractmethod
    def get_voices(self) -> list:
        """Get list of available voices."""
        pass

    def is_available(self) -> bool:
        """Check if engine is available (dependencies installed)."""
        return True

    def get_dependency_error(self) -> str | None:
        """Get diagnostic import error message if engine is unavailable."""
        from ..utils import get_engine_import_error
        return get_engine_import_error(self.name)

    def cleanup(self):
        """Clean up engine resources."""
        pass
