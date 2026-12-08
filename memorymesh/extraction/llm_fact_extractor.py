from datetime import datetime
from typing import Protocol

from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.extraction.llm_extraction_schema import LLMExtractionBatch


class LLMFactExtractor(Protocol):
    """Provider-independent interface for structured extraction of one input."""

    def extract(self, text: str, reference_timestamp: datetime) -> list[LLMFact]:
        """Return extracted fact DTOs for the raw input and its episode time."""
        ...


class LLMExtractionBatchProvider(Protocol):
    """Optional extension for providers returning facts and relations together."""

    def extract_batch(self, text: str, reference_timestamp: datetime) -> LLMExtractionBatch:
        """Return all structured extraction categories from one API request."""
        ...
