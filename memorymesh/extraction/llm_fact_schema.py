from pydantic import BaseModel, ConfigDict
from memorymesh.schemas.memory import FactCertainty


class LLMFact(BaseModel):
    """The exact fact fields an LLM may extract; system metadata is excluded."""

    model_config = ConfigDict(extra="forbid")

    text: str
    subject: str
    attribute: str
    value: str
    context: dict[str, str]
    valid_from: str | None
    valid_until: str | None
    certainty: FactCertainty
