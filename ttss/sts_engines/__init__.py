"""
TTSS STS Engine Base - Abstract base class for Speech-to-Speech (Voice Conversion) engines.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class STSEngine(ABC):
    """Abstract base class for Speech-to-Speech (Voice Conversion) engines."""

    name: str = "base"
    supports_zero_shot: bool = True
    supports_streaming: bool = False
    requires_gpu: bool = True

    @abstractmethod
    def convert(
        self,
        source_audio: str,
        reference_audio: str,
        output_file: str,
        **kwargs: Any
    ) -> str:
        """Convert source speech audio into the voice of reference audio.
        
        Args:
            source_audio: Path to input source speech audio file to be converted.
            reference_audio: Path to reference target speaker audio file for voice cloning.
            output_file: Path to save output converted audio.
            **kwargs: Engine-specific parameters (e.g., pitch shifting, diffusion steps).
            
        Returns:
            Path to output audio file.
        """
        pass

    def is_available(self) -> bool:
        """Check if STS engine dependencies are installed."""
        return True

    def get_dependency_error(self) -> str | None:
        """Get diagnostic import error message if engine is unavailable."""
        from ..utils import get_engine_import_error
        return get_engine_import_error(self.name)

    def cleanup(self) -> None:
        """Clean up engine resources and free VRAM."""
        pass
