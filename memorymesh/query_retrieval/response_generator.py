from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(min_length=1)


class ResponseGenerator(Protocol):
    def generate(self, question: str, memories: list[dict]) -> GeneratedAnswer:
        """Return an answer based only on the final retrieved memory evidence."""
        ...
