import os
import logging
from datetime import datetime
from typing import Any

from pydantic import TypeAdapter, ValidationError

from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.gemini_prompt import SYSTEM_INSTRUCTIONS, build_user_content
from memorymesh.extraction.llm_fact_extractor import LLMFactExtractor
from memorymesh.extraction.llm_extraction_schema import LLMExtractionBatch
from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.schemas.relationship import RelationshipClaim


logger = logging.getLogger(__name__)

_FACT_FIELDS = tuple(LLMFact.model_fields)
_RELATIONSHIP_FIELDS = tuple(RelationshipClaim.model_fields)


def _gemini_response_schema() -> dict[str, Any]:
    """Return one Developer API schema for property and relation extraction."""
    fact_item = {
        "type": "OBJECT",
        "properties": {
            "text": {"type": "STRING"},
            "subject": {"type": "STRING"},
            "attribute": {"type": "STRING"},
            "value": {"type": "STRING"},
            "context": {
                "type": "OBJECT",
                "properties": {key: {"type": "STRING"} for key in ContextExtractor.PATTERNS},
            },
            "valid_from": {"type": "STRING", "nullable": True},
            "valid_until": {"type": "STRING", "nullable": True},
            "certainty": {"type": "STRING", "enum": ["CONFIRMED", "UNCERTAIN"]},
        },
        "required": list(_FACT_FIELDS),
    }
    relationship_item = {
        "type": "OBJECT",
        "properties": {
            "text": {"type": "STRING"},
            "source_entity": {"type": "STRING"},
            "predicate": {"type": "STRING"},
            "target_entity": {"type": "STRING"},
            "context": {
                "type": "OBJECT",
                "properties": {key: {"type": "STRING"} for key in ContextExtractor.PATTERNS},
            },
            "valid_from": {"type": "STRING", "nullable": True},
            "valid_until": {"type": "STRING", "nullable": True},
            "certainty": {"type": "STRING", "enum": ["CONFIRMED", "UNCERTAIN"]},
        },
        "required": list(_RELATIONSHIP_FIELDS),
    }
    return {
        "type": "OBJECT",
        "properties": {
            "facts": {"type": "ARRAY", "items": fact_item},
            "relationships": {"type": "ARRAY", "items": relationship_item},
        },
        "required": ["facts", "relationships"],
    }


class GeminiConfigurationError(ValueError):
    """Gemini API configuration is missing or invalid."""


class GeminiFactExtractor(LLMFactExtractor):
    """Gemini Developer API adapter for structured MemoryMesh fact extraction."""

    def __init__(self, client: Any | None = None):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is required to use GeminiFactExtractor"
            )

        self.model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if not self.model:
            self.model = "gemini-3.5-flash-lite"

        if client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError(
                    "Gemini support is not installed; install with: pip install -e '.[gemini]'"
                ) from exc
            # vertexai=False explicitly selects the Gemini Developer API.
            client = genai.Client(api_key=api_key, vertexai=False)
        self._client = client
        self._fact_list_adapter = TypeAdapter(list[LLMFact])
        self._batch_adapter = TypeAdapter(LLMExtractionBatch)

    def extract(self, text: str, reference_timestamp: datetime) -> list[LLMFact]:
        """Backward-compatible property-fact API."""
        return self.extract_batch(text, reference_timestamp).facts

    def extract_batch(self, text: str, reference_timestamp: datetime) -> LLMExtractionBatch:
        """Extract facts and relationships in one Gemini Developer API call."""
        user_content = build_user_content(text, reference_timestamp)
        logger.info("Gemini API request started (model=%s)", self.model)
        response = self._client.models.generate_content(
            model=self.model,
            contents=user_content,
            config={
                "system_instruction": SYSTEM_INSTRUCTIONS,
                "response_mime_type": "application/json",
                "response_schema": _gemini_response_schema(),
            },
        )
        logger.info("Gemini API response received (model=%s)", self.model)
        response_text = getattr(response, "text", None)
        if not isinstance(response_text, str) or not response_text.strip():
            raise ValueError("Gemini returned an empty structured response")
        # Continue accepting the legacy bare fact array from older provider
        # responses while all new requests ask for the two-list object.
        if response_text.lstrip().startswith("["):
            return LLMExtractionBatch(facts=self._fact_list_adapter.validate_json(response_text))
        try:
            return self._batch_adapter.validate_json(response_text)
        except ValidationError as exc:
            # A prior object response may contain facts but omit the newly added
            # relationships key. Local Pydantic validation remains strict for
            # every supplied item and rejects unknown top-level fields.
            import json

            payload = json.loads(response_text)
            if isinstance(payload, dict) and "relationships" not in payload:
                payload["relationships"] = []
                return self._batch_adapter.validate_python(payload)
            raise exc
