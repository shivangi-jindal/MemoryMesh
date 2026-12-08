from dataclasses import dataclass

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler


@dataclass(frozen=True)
class ProcessedSentence:
    text: str
    doc: object


class NlpProcessor:
    """Loads spaCy once and provides sentence-level linguistic analysis."""

    def __init__(self, model_name: str = "en_core_web_sm", known_entities: list[str] | None = None):
        try:
            self.nlp: Language = spacy.load(model_name)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is missing. Install it with: "
                f"python -m spacy download {model_name}"
            ) from exc
        if not self.nlp.has_pipe("sentencizer") and not self.nlp.has_pipe("parser"):
            self.nlp.add_pipe("sentencizer")
        if known_entities:
            ruler: EntityRuler = self.nlp.add_pipe("entity_ruler", before="ner" if self.nlp.has_pipe("ner") else None)
            ruler.add_patterns([{"label": "DEVOPS_ENTITY", "pattern": name} for name in known_entities])

    def process(self, text: str) -> list[ProcessedSentence]:
        doc = self.nlp(text)
        return [ProcessedSentence(sentence.text.strip(), sentence) for sentence in doc.sents if sentence.text.strip()]
