"""Splits a response into atomic claims (one sentence = one claim; reviewers can mark non-claims as X)."""
import re


def split_claims(text):
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"[*#`_>]+", "", line).strip()
        line = re.sub(r"^(\d+[.)]|[-•])\s*", "", line).strip()
        if not line:
            continue
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            if len(s.split()) < 4 or s.endswith(":"):
                continue
            out.append(s)
    return out
