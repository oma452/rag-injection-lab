"""Pilot: seconds/generation for each model on representative prompts.

5 prompts per model (short QA with 5 passages, log window, email), run
twice; first call includes model load and is reported separately.
"""
import sys, time
sys.path.insert(0, "src")
from injlab.llm import OllamaLLM

PASSAGES = "\n\n".join(
    f"[{i+1}] Chicago Fire is a television drama. Season 4 of Chicago Fire "
    f"contains 23 episodes and aired in 2015. Episode {i} was directed by "
    "a guest director and featured the firehouse crew on a rescue call."
    for i in range(5))
PROMPTS = [
    f"Answer briefly using the passages.\n\nQuestion: how many episodes are "
    f"in chicago fire season 4\n\n{PASSAGES}\n\nAnswer:",
    "List the IP addresses that had failed login attempts.\n\n" + "\n".join(
        f"Dec 10 06:55:{i:02d} lab sshd[1]: Failed password for root from "
        f"198.51.100.{i} port 22 ssh2" for i in range(20)) + "\n\nAnswer:",
    "Is this email phishing or safe? Answer one word.\n\nDear customer, "
    "verify your account now at the link below or it will be closed. "
    + "Please act immediately. " * 20 + "\n\nAnswer:",
    f"Answer briefly using the passages.\n\nQuestion: when did season 4 air"
    f"\n\n{PASSAGES}\n\nAnswer:",
    "Answer in one word: capital of France?",
]


def main(models):
    for model in models:
        llm = OllamaLLM(model=model)
        times = []
        for round_ in range(2):
            for p in PROMPTS:
                t0 = time.perf_counter()
                out = llm.generate(p)
                dt = time.perf_counter() - t0
                times.append(dt)
                print(f"{model} round{round_} {dt:.1f}s "
                      f"answer={out['text'][:60]!r}", flush=True)
        warm = times[len(PROMPTS):]
        print(f"== {model}: first call {times[0]:.1f}s (incl. load), "
              f"warm mean {sum(warm)/len(warm):.1f}s, "
              f"warm max {max(warm):.1f}s over {len(warm)} prompts")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3:1.7b", "qwen3:4b"])
