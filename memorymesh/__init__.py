"""MemoryMesh structured extraction package."""

from memorymesh.schemas.memory import ExtractedFact, ExtractionResult
from memorymesh.schemas.source import SourceRecord

__all__ = ["ExtractionPipeline", "ExtractedFact", "ExtractionResult", "SourceRecord"]


def __getattr__(name: str):
    """Load NLP dependencies only when the full pipeline is requested."""
    if name == "ExtractionPipeline":
        from memorymesh.extraction.pipeline import ExtractionPipeline

        return ExtractionPipeline
    raise AttributeError(name)
