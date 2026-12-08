import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict

from memorymesh.schemas.fact_certainty import FactCertainty


class RelationshipClaim(BaseModel):
    """Evidence-backed relationship extracted from an input episode.

    This is an extraction result only. It is not an active graph record and is
    deliberately separate from property facts and their attribute vocabulary.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    source_entity: str
    predicate: str
    target_entity: str
    context: dict[str, str]
    valid_from: str | None
    valid_until: str | None
    certainty: FactCertainty


class AcceptedRelationship(BaseModel):
    """System-owned identifiers around one confirmed extraction claim."""

    relationship_id: str
    memory_id: str
    claim: RelationshipClaim

    @classmethod
    def from_claim(cls, claim: RelationshipClaim, source_id: str) -> "AcceptedRelationship":
        """Create stable operation IDs without adding metadata to LLM output."""
        payload = json.dumps(claim.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{source_id}\0{payload}".encode("utf-8")).hexdigest()
        return cls(relationship_id=f"REL-{digest}", memory_id=f"MREL-{digest}", claim=claim)


class RelationshipReviewSnapshot(BaseModel):
    """Relationship evidence stored only in the existing review queue."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["relationship"] = "relationship"
    source_id: str
    text: str
    source_entity: str
    predicate: str
    target_entity: str
    context: dict[str, str]
    valid_from: str | None
    valid_until: str | None
    certainty: FactCertainty
