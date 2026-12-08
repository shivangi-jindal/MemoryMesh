from datetime import datetime

from memorymesh.extraction.context_extractor import ContextExtractor
from memorymesh.extraction.entity_extractor import EntityExtractor
from memorymesh.extraction.temporal_extractor import TemporalExtractor
from memorymesh.extraction.uncertainty_detector import UncertaintyDetector
from memorymesh.schemas.memory import FactCertainty
from memorymesh.schemas.relationship import RelationshipClaim


class RelationshipClaimExtractor:
    """Conservatively extracts explicit directed relations from spaCy parses."""

    SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj"}
    OBJECT_DEPS = {"obj", "dobj", "pobj", "obl"}

    def __init__(self, entities: EntityExtractor | None = None):
        self.entities = entities or EntityExtractor()
        self.context = ContextExtractor()
        self.temporal = TemporalExtractor()
        self.uncertainty = UncertaintyDetector()

    @staticmethod
    def _span_root(doc, start: int, end: int):
        tokens = [token for token in doc if start <= token.idx < end]
        if not tokens:
            return None
        for token in tokens:
            if token.dep_ in RelationshipClaimExtractor.SUBJECT_DEPS | RelationshipClaimExtractor.OBJECT_DEPS:
                return token
        token_indexes = {token.i for token in tokens}
        return next((token for token in tokens if token.head.i not in token_indexes), tokens[-1])

    @staticmethod
    def _predicate_text(doc, verb, target_start: int) -> str:
        # Keep an explicit linking preposition (e.g. "depends on") when its
        # token belongs to the predicate and occurs immediately before target.
        predicate_tokens = [
            token for token in doc
            if verb.idx <= token.idx < target_start
            and token.pos_ not in {"DET", "PUNCT", "AUX"}
        ]
        if not predicate_tokens:
            return ""
        return " ".join(token.text for token in predicate_tokens).strip(" \t,;:")

    def extract(
        self,
        sentence: str,
        doc,
        reference_timestamp: datetime,
    ) -> tuple[RelationshipClaim | None, str | None]:
        """Return a claim only when syntax supports a clear directed relation."""
        mentions = self.entities.extract_mentions(sentence)
        if len(mentions) < 2:
            return None, None
        if doc is None or not all(hasattr(token, "dep_") for token in doc):
            return None, "Multiple entities were found, but the relationship direction could not be determined safely."
        if len(mentions) != 2:
            return None, "Multiple entities were found, but the relationship endpoints were ambiguous."

        first, second = mentions
        first_root = self._span_root(doc, first[1], first[2])
        second_root = self._span_root(doc, second[1], second[2])
        if first_root is None or second_root is None:
            return None, "The relationship endpoints could not be aligned to the sentence parse."

        candidates = []
        for source, target, source_root, target_root in (
            (first, second, first_root, second_root),
            (second, first, second_root, first_root),
        ):
            if source_root.dep_ not in self.SUBJECT_DEPS or target_root.dep_ not in self.OBJECT_DEPS:
                continue
            verbs = [
                token for token in doc
                if source[2] <= token.idx < target[1]
                and token.pos_ == "VERB"
                and token.lemma_.casefold() not in {"be", "have"}
            ]
            if len(verbs) != 1:
                continue
            verb = verbs[0]
            predicate = self._predicate_text(doc, verb, target[1])
            if not predicate:
                continue
            candidates.append((source, target, predicate))
        if len(candidates) != 1:
            return None, "The sentence contains entities but no unambiguous explicit directed relationship."

        source, target, predicate = candidates[0]
        certainty = (
            FactCertainty.UNCERTAIN
            if self.uncertainty.is_uncertain(sentence)
            else FactCertainty.CONFIRMED
        )
        valid_from = self.temporal.extract_valid_from(
            sentence,
            reference_timestamp,
            fallback_to_reference=certainty == FactCertainty.CONFIRMED,
        )
        valid_until = self.temporal.extract_valid_until(sentence, reference_timestamp)
        claim = RelationshipClaim(
            text=sentence,
            source_entity=source[0],
            predicate=predicate,
            target_entity=target[0],
            context=self.context.extract(sentence),
            valid_from=valid_from,
            valid_until=valid_until,
            certainty=certainty,
        )
        if valid_from is not None and valid_until is not None:
            start_time = datetime.fromisoformat(valid_from)
            end_time = datetime.fromisoformat(valid_until)
            if end_time < start_time:
                return claim, "The relationship validity end precedes its start and requires review."
        return claim, None
