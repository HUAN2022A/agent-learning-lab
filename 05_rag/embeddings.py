"""Small deterministic embedding model used for local RAG tests and demos."""

import hashlib
import math
import re
from collections.abc import Iterable

TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


class HashingEmbeddingModel:
    """Create normalized bag-of-words embeddings without external services."""

    def __init__(self, dimension: int = 256) -> None:
        """Create an embedding model with a fixed vector dimension."""
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:
        """Embed one text string into a unit-length vector."""
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        return normalize(vector)

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed many texts."""
        return [self.embed(text) for text in texts]


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word-like units."""
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def normalize(vector: list[float]) -> list[float]:
    """Return a unit-length copy of a vector."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute non-negative cosine similarity for normalized vectors."""
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    score = sum(a * b for a, b in zip(left, right, strict=True))
    return max(0.0, min(1.0, score))
