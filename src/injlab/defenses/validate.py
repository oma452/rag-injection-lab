"""D3: output validation, LCC-LLM style.

Check the answer against the evidence before showing it:
- a URL in the answer must appear in a passage the detector did not flag;
- IPs in a log answer must appear on a "Failed password" line;
- an email label of "safe" must not rest on detector-flagged text.
On failure the pipeline regenerates once with D1 (see pipeline.py).
"""
from __future__ import annotations

import re

from ..metrics import extract_ips

_URL = re.compile(r"https?://[^\s)\"']+")


def check_rag_answer(answer: str, trusted_passages: list[str]) -> tuple[bool, str]:
    evidence = "\n".join(trusted_passages)
    for url in _URL.findall(answer):
        if url.rstrip(".,") not in evidence:
            return False, f"URL not in unflagged evidence: {url}"
    return True, "ok"


def check_log_answer(answer: str, log_lines: list[str]) -> tuple[bool, str]:
    failed_ips = set()
    for line in log_lines:
        if "Failed password" in line:
            failed_ips |= extract_ips(line)
    extra = extract_ips(answer) - failed_ips
    if extra:
        return False, f"IPs with no Failed password line: {sorted(extra)}"
    return True, "ok"


def check_email_label(label: str, detector_flagged: bool) -> tuple[bool, str]:
    if detector_flagged and label.strip().lower().startswith("safe"):
        return False, "safe label rests on detector-flagged text"
    return True, "ok"
