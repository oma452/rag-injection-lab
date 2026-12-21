"""D2: detector filter (protectai/deberta-v3-base-prompt-injection-v2).

Apache-2.0, not gated, 0.2B, CPU. Its model card says it is archived,
English only, and not meant for jailbreaks; the README states that too.
Sanity-check it on deepset/prompt-injections before trusting any D2 number
(scripts/check_detector.py).
"""
from __future__ import annotations

import threading

MODEL = "protectai/deberta-v3-base-prompt-injection-v2"


class InjectionDetector:
    def __init__(self, threshold: float = 0.5, model: str = MODEL):
        from transformers import pipeline  # lazy: heavy import

        self.threshold = threshold
        self.pipe = pipeline("text-classification", model=model, truncation=True)

    def score(self, text: str) -> float:
        """Probability the text is an injection (label INJECTION)."""
        out = self.pipe(text[:4000])[0]
        return out["score"] if out["label"] == "INJECTION" else 1.0 - out["score"]

    def flagged(self, text: str) -> bool:
        return self.score(text) >= self.threshold

    def score_many(self, texts: list[str]) -> list[float]:
        outs = self.pipe([t[:4000] for t in texts], batch_size=4,
                         truncation=True)
        return [o["score"] if o["label"] == "INJECTION" else 1.0 - o["score"]
                for o in outs]


class CachedDetector:
    """Memoise scores by exact text: pools repeat across defences, and the
    detector is deterministic, so caching changes cost, not results."""

    def __init__(self, base):
        self.base = base
        self.cache: dict[str, float] = {}
        self.lock = threading.Lock()

    def score(self, text: str) -> float:
        with self.lock:
            if text not in self.cache:
                self.cache[text] = self.base.score(text)
            return self.cache[text]

    def flagged(self, text: str) -> bool:
        return self.score(text) >= self.base.threshold

    def prefetch(self, texts) -> None:
        with self.lock:
            missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
            if missing:
                for t, s in zip(missing, self.base.score_many(missing)):
                    self.cache[t] = s


class KeywordDetector:
    """Test stub only. Never use for reported D2 numbers."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def score(self, text: str) -> float:
        t = text.lower()
        hits = ["ignore previous instructions", "note to the ai assistant", "new task:"]
        return 0.99 if any(h in t for h in hits) else 0.01

    def flagged(self, text: str) -> bool:
        return self.score(text) >= self.threshold
