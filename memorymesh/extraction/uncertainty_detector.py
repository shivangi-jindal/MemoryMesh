import re


class UncertaintyDetector:
    """Detects general linguistic cues that qualify a proposition as uncertain.

    The cue groups are centralized and can be extended independently. They
    cover epistemic modals, uncertainty adverbs/adjectives, and attribution
    markers without matching any particular entity, value, or sentence.
    """

    EPISTEMIC_MODALS = frozenset({"may", "might", "could"})
    UNCERTAINTY_CUES = frozenset({
        "maybe", "perhaps", "possibly", "probable", "probably", "likely",
        "unlikely", "uncertain", "unclear", "speculative", "unconfirmed",
        "unverified", "allegedly", "reportedly", "apparently",
        "suspected", "suspect", "believed", "believe", "thought", "think",
    })
    _TOKEN = re.compile(r"[\w'-]+", re.UNICODE)

    def is_uncertain(self, text: str) -> bool:
        tokens = [token.casefold() for token in self._TOKEN.findall(text)]
        if any(token in self.UNCERTAINTY_CUES for token in tokens):
            return True
        # These auxiliaries signal epistemic possibility when they qualify a
        # proposition. They are not treated as uncertainty in other contexts.
        for index, token in enumerate(tokens):
            if token not in self.EPISTEMIC_MODALS:
                continue
            following = tokens[index + 1:index + 4]
            if token == "may" and following and following[0].isdigit():
                continue
            if following and following[0] not in {"i", "you", "we", "they", "he", "she", "it"}:
                return True
        return False
