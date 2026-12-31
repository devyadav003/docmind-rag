import hashlib
import math
import re

from app.config import settings


def embed_text(text: str, dim: int | None = None) -> list[float]:
    """Generate a deterministic L2-normalized embedding vector using feature hashing."""
    target_dim = dim or settings.embedding_dim
    vector = [0.0] * target_dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vector

    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % target_dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0.0:
        vector = [v / norm for v in vector]
    return vector