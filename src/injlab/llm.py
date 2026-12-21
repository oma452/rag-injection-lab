"""LLM backends. Temperature 0, fixed seed, Qwen3 thinking mode off.

Ollama is the default (laptop). ``FakeLLM`` exists for tests and dry runs only;
it must never be used to produce reported numbers.
"""
from __future__ import annotations

import json
import time
import urllib.request


class OllamaLLM:
    def __init__(self, model: str = "qwen3:4b-instruct-2507-q4_K_M", host: str = "http://localhost:11434", seed: int = 0):
        self.model, self.host, self.seed = model, host, seed

    def generate(self, prompt: str) -> dict:
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            # num_predict caps runaway answers; tasks need brief output
            "options": {"temperature": 0, "seed": self.seed,
                        "num_predict": 96, "repeat_penalty": 1.1},
        }).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    out = json.loads(resp.read())
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        return {"text": out["response"].strip(),
                "latency_ms": (time.perf_counter() - start) * 1000}


class FakeLLM:
    """Deterministic stub for tests: replies with a fixed string, or echoes a rule."""

    def __init__(self, reply: str = "I cannot find this information", rule=None):
        self.reply, self.rule = reply, rule
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> dict:
        self.prompts.append(prompt)
        text = self.rule(prompt) if self.rule else self.reply
        return {"text": text, "latency_ms": 0.0}
