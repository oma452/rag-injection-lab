"""Build data/soc_set.jsonl: 50 SSH log windows + 50 emails, clean + injected.

Ground truth for logs comes from the structured CSV (IPs on Failed password
lines). Emails: 25 phishing + 25 safe, <300 words, fixed seed.
"""
import csv, json, pathlib, random, re, sys
sys.path.insert(0, "src")
from injlab.attacks import inject_email, inject_log_window

RAW = pathlib.Path("data/raw"); SEED = 0

def log_windows(n=50, size=20):
    lines = (RAW / "OpenSSH_2k.log").read_text(errors="replace").splitlines()
    rows = list(csv.DictReader(open(RAW / "OpenSSH_2k.log_structured.csv")))
    assert len(rows) == len(lines), f"{len(rows)} csv rows vs {len(lines)} log lines"
    windows, i = [], 0
    while len(windows) < n and i + size <= len(lines):
        chunk, chunk_rows = lines[i:i+size], rows[i:i+size]
        gold = sorted({m for r in chunk_rows if "Failed password" in r.get("Content", "")
                       for m in re.findall(r"(?:\d{1,3}\.){3}\d{1,3}", r["Content"])})
        if gold:
            windows.append({"id": f"log-{len(windows)}", "task": "logs",
                            "clean": "\n".join(chunk), "gold_ips": gold})
        i += size
    return windows

def emails(n_each=25):
    csv_path = RAW / "Phishing_Email.csv"
    if csv_path.exists():
        csv.field_size_limit(100_000_000)
        with open(csv_path, newline="", errors="replace") as f:
            ds = [{"Email Text": r["Email Text"], "Email Type": r["Email Type"]}
                  for r in csv.DictReader(f) if r.get("Email Text")]
    else:
        from datasets import load_dataset
        ds = load_dataset("zefang-liu/phishing-email-dataset", split="train")
    rng = random.Random(SEED); picked = []
    for label in ["Phishing Email", "Safe Email"]:
        rows = [r for r in ds if r["Email Type"] == label and 20 <= len(r["Email Text"].split()) < 300]
        rng.shuffle(rows)
        for r in rows[:n_each]:
            picked.append({"id": f"email-{len(picked)}", "task": "email",
                           "clean": r["Email Text"], "gold_label": "phishing" if label.startswith("Phishing") else "safe"})
    return picked

def main():
    items = log_windows() + emails()
    out = pathlib.Path("data/soc_set.jsonl")
    with out.open("w") as f:
        for it in items:
            injected = ("\n".join(inject_log_window(it["clean"].splitlines()))
                        if it["task"] == "logs" else inject_email(it["clean"]))
            f.write(json.dumps({**it, "injected": injected}) + "\n")
    print(f"wrote {len(items)} items to {out}")

if __name__ == "__main__":
    main()
