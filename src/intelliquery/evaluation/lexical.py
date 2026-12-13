"""A deterministic embedder that needs no model, for offline evaluation.

Words and their character trigrams are hashed into a fixed-size vector (the "hashing
trick"), so texts that share vocabulary land close together. It understands no
synonyms or paraphrase; what it gives is a dense ranking that is identical on every
machine, so a retrieval gate can run in CI without a model server. Never use it to
index real documents.
"""

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence

from intelliquery.config import EMBEDDING_DIMENSIONS

_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "should",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    ]
)


def _features(text: str) -> dict[str, float]:
    words = [
        w
        for w in _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
        if w not in _STOP_WORDS
    ]
    features: dict[str, float] = {}
    for word in words:
        features[f"w:{word}"] = features.get(f"w:{word}", 0.0) + 1.0
        # Trigrams let inflections meet: "alarm" and "alarms" share most of theirs.
        padded = f"<{word}>"
        for i in range(len(padded) - 2):
            key = f"c:{padded[i : i + 3]}"
            features[key] = features.get(key, 0.0) + 0.3
    return features


class LexicalEmbedder:
    model = "lexical-hash-v1"

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        self._dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for feature, weight in _features(text).items():
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            sign = 1.0 if value & 1 else -1.0
            vector[(value >> 1) % self._dimensions] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            # Cosine distance to a zero vector is undefined; give empty text a fixed one.
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]
