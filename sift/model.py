"""Online logistic regression over sparse string features.

Small enough to retrain from scratch on every keystroke, and every score decomposes
into per-feature contributions, which is what makes the "why" panel honest.
"""

from __future__ import annotations

import math
import random
from collections import Counter

Example = tuple[list[str], float, float]  # features, label in {0, 1}, weight

# Cold-start beliefs. Training starts here and overrides them as evidence arrives.
PRIORS = {
    "wrote_to_sender": 1.5,
    "to_me_direct": 0.5,
    "gmail_important": 0.5,
    "cat:promotions": -1.2,
    "cat:social": -0.8,
    "has_unsub": -0.6,
    "noreply": -0.5,
}

MIN_FEATURE_COUNT = 2


def sigmoid(x: float) -> float:
    if x < -30:
        return 0.0

    if x > 30:
        return 1.0

    return 1.0 / (1.0 + math.exp(-x))


class Model:
    def __init__(self) -> None:
        self.weights: dict[str, float] = dict(PRIORS)

    def fit(self, examples: list[Example], epochs: int = 8, rate: float = 0.4) -> None:
        self.weights = dict(PRIORS)

        if not examples:
            return

        # A feature seen once is a fingerprint of that one mail, not a pattern.
        counts = Counter(f for feats, _, _ in examples for f in feats)
        vocab = {f for f, n in counts.items() if n >= MIN_FEATURE_COUNT}
        vocab |= set(PRIORS)

        pruned = [([f for f in feats if f in vocab], y, w) for feats, y, w in examples]
        grad_sq: dict[str, float] = {}
        rng = random.Random(0)

        for _ in range(epochs):
            rng.shuffle(pruned)

            for feats, y, weight in pruned:
                error = (self.score(feats) - y) * weight

                for f in feats:
                    grad_sq[f] = grad_sq.get(f, 0.0) + error * error
                    step = rate * error / math.sqrt(grad_sq[f] + 1e-8)
                    self.weights[f] = self.weights.get(f, 0.0) - step

    def score(self, feats: list[str]) -> float:
        total = sum(self.weights.get(f, 0.0) for f in feats)

        return sigmoid(total)

    def explain(self, feats: list[str], limit: int = 5) -> list[tuple[str, float]]:
        parts = [(f, self.weights.get(f, 0.0)) for f in feats if f != "bias"]
        parts = [(f, w) for f, w in parts if abs(w) >= 0.15]
        parts.sort(key=lambda part: -abs(part[1]))

        return parts[:limit]


def auc(scores: list[float], labels: list[float]) -> float | None:
    """Probability a random engaged mail outranks a random ignored one."""
    positives = [s for s, y in zip(scores, labels) if y >= 0.5]
    negatives = [s for s, y in zip(scores, labels) if y < 0.5]

    if not positives or not negatives:
        return None

    wins = 0.0

    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5

    return wins / (len(positives) * len(negatives))
