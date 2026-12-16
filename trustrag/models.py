"""Model wrappers: LLM (Ollama), sentence embedder and NLI cross-encoder.

backend: real  -> Ollama + sentence-transformers + Hugging Face NLI model (use for all paper results)
backend: stub  -> tiny deterministic stand-ins so the code can be smoke-tested without downloads.
"""
import json
import re
import time

import numpy as np
import requests

NEG_WORDS = {"not", "no", "never", "poor", "bad", "loud", "noisy", "leak", "leaks", "leaked", "broke", "broken",
             "stopped", "defective", "terrible", "worst", "fail", "failed", "cheap", "flimsy", "doesn't", "didn't",
             "won't", "complaints", "problem", "problems"}


# ---------------------------------------------------------------- LLM
class OllamaLLM:
    def __init__(self, cfg):
        m = cfg["models"]
        self.url = m["ollama_url"].rstrip("/") + "/api/chat"
        self.model = m["llm"]
        self.options = {"temperature": m["temperature"], "num_predict": m["max_tokens"], "seed": cfg["seed"]}
        self.calls = 0
        self.tokens = 0

    def chat(self, system, user):
        payload = {"model": self.model, "stream": False, "options": self.options,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = requests.post(self.url, json=payload, timeout=600)
        r.raise_for_status()
        out = r.json()
        self.calls += 1
        self.tokens += out.get("prompt_eval_count", 0) + out.get("eval_count", 0)
        return out["message"]["content"].strip()


class StubLLM:
    """Testing only. Returns the evidence lines it was given, so pipelines can run without a model."""

    def __init__(self, cfg):
        self.model = "stub"
        self.calls = 0
        self.tokens = 0

    def chat(self, system, user):
        self.calls += 1
        lines = [l.strip("- ").strip() for l in user.splitlines() if l.strip().startswith("- ")]
        return " ".join(lines[:6]) if lines else "No answer."


# ---------------------------------------------------------------- embedder
class STEmbedder:
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(cfg["models"]["embedder"], device="cpu")

    def encode(self, texts, batch_size=64):
        v = self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=len(texts) > 500,
                              normalize_embeddings=True)
        return np.asarray(v, dtype="float32")


class StubEmbedder:
    def __init__(self, cfg):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vec = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2", ngram_range=(1, 2))

    def encode(self, texts, batch_size=64):
        return self.vec.transform(list(texts)).toarray().astype("float32")


# ---------------------------------------------------------------- NLI
class HFNLI:
    """Returns (p_entail, p_contradict) for premise/hypothesis pairs."""

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = cfg["models"]["nli"]
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(self.device)
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.ent = [i for i, l in labels.items() if l.startswith("entail")][0]
        self.con = [i for i, l in labels.items() if l.startswith("contra")][0]

    def score(self, pairs, batch_size=32):
        out = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = self.tok([p for p, _ in batch], [h for _, h in batch], truncation=True, max_length=256,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            out.extend((float(p[self.ent]), float(p[self.con])) for p in probs)
        return out


class StubNLI:
    def score(self, pairs, batch_size=32):
        res = []
        for prem, hyp in pairs:
            pw, hw = set(_words(prem)), set(_words(hyp))
            content = hw - {"the", "a", "is", "and", "it", "of", "to", "for", "reviewers", "report", "that", "this"}
            overlap = len(content & pw) / max(1, len(content))
            neg_p, neg_h = bool(pw & NEG_WORDS), bool(hw & NEG_WORDS)
            if overlap > 0.25 and neg_p != neg_h:
                res.append((0.05, min(0.95, 0.3 + overlap)))
            else:
                res.append((min(0.95, overlap * 1.2), 0.05))
        return res


def _words(t):
    return re.findall(r"[a-z']+", t.lower())


def load_models(cfg, need_llm=True, need_nli=True):
    stub = cfg["models"]["backend"] == "stub"
    emb = StubEmbedder(cfg) if stub else STEmbedder(cfg)
    nli = (StubNLI() if stub else HFNLI(cfg)) if need_nli else None
    preview = cfg["models"].get("llm_preview", False)
    llm = (StubLLM(cfg) if stub or preview else OllamaLLM(cfg)) if need_llm else None
    return emb, nli, llm


def check_ollama(cfg):
    try:
        r = requests.get(cfg["models"]["ollama_url"].rstrip("/") + "/api/tags", timeout=5)
        names = [m["name"] for m in r.json().get("models", [])]
        return cfg["models"]["llm"] in names or any(n.startswith(cfg["models"]["llm"]) for n in names), names
    except Exception as e:  # noqa
        return False, str(e)
