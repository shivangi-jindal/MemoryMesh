from pydantic import BaseModel, ConfigDict, Field

from memorymesh.extraction.llm_fact_schema import LLMFact
from memorymesh.schemas.relationship import RelationshipClaim


class LLMExtractionBatch(BaseModel):
    """One atomic structured response containing property and relation claims."""

    model_config = ConfigDict(extra="forbid")

    facts: list[LLMFact]
    # Default permits parsing earlier object-shaped responses from test doubles
    # and compatible providers that did not yet emit this field.
    relationships: list[RelationshipClaim] = Field(default_factory=list)
