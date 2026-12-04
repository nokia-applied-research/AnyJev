"""Ollama backend over the native ``/api/generate`` HTTP API (raw / L0).

One request per prompt with ``raw=True``, ``stream=False``, ``logprobs=True``,
``top_logprobs=20`` (Ollama's server cap) and ``options={"num_predict": 1, "temperature": 0.0}``.
AnyJev renders the Hugging Face chat template itself (with thinking disabled) and sends the
rendered text verbatim; Ollama re-tokenizes that raw text with the GGUF's own tokenizer and
returns the top-N next-token log-probabilities with raw token byte arrays.

    ollama serve
    Decider(OllamaBackend("http://localhost:11434", "qwen2.5:0.5b", "Qwen/Qwen2.5-0.5B-Instruct"))

**Constraints and fail-closed behaviour.** Ollama's public ``/api/generate`` endpoint caps
``top_logprobs`` at 20 and does not support ``allowed_token_ids`` or ``logit_bias``. If any
requested label token falls outside the returned top-N candidates, this backend raises
:class:`~anyjev.readout.LabelTokenError` naming the prompt index and the missing labels rather
than substituting a fabricated floor value.

**Tokenizer agreement.** Because Ollama accepts text (not token ids) and does not return the
prompt's token ids, this backend assumes the Hugging Face tokenizer and the GGUF's tokenizer
agree on both the rendered prompt and every single-token label. Check agreement and refusal
rates by ``K`` on your model with ``scripts/ollama_parity.py``.

**Exact full-vocabulary alternative.** This backend is for talking to a running Ollama server.
For exact full-vocabulary scoring of the same model with zero refusals, use
:class:`~anyjev.backends.llamacpp.LlamaCppBackend` directly on the Ollama GGUF blob.

Checked against Ollama 0.40.x (0.40.21; ``top_logprobs`` cap 20). L2 hidden states are not
available through Ollama.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import urllib.request
from typing import Any, Dict, List, Sequence

import numpy as np

from anyjev.readout import LabelTokenError

MAX_TOP_LOGPROBS = 20


def _token_bytes(tokenizer: Any, tid: int) -> bytes:
    """Raw UTF-8 bytes of a single token id from the HF tokenizer (or a test stub)."""
    try:
        decoded = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        decoded = tokenizer.decode([tid])
    # SentencePiece single-token decode drops the leading space from "▁X"; recover it when present.
    conv = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(conv):
        piece = conv(tid)
        if isinstance(piece, str) and piece.startswith("\u2581") and decoded == piece[1:]:
            decoded = " " + decoded
    return decoded.encode("utf-8")


def _extract_byte_logprobs(out: Dict[str, Any]) -> Dict[bytes, float]:
    """Build {token_bytes: logprob} from an Ollama ``/api/generate`` response."""
    rows = out.get("logprobs")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise RuntimeError(
            "Ollama did not return token log-probabilities; ensure the server supports "
            "logprobs on /api/generate")
    first = rows[0]
    candidates: List[Dict[str, Any]] = []
    top = first.get("top_logprobs")
    if isinstance(top, list):
        candidates.extend(e for e in top if isinstance(e, dict))
    if "bytes" in first and "logprob" in first:
        candidates.append(first)

    by_bytes: Dict[bytes, float] = {}
    for entry in candidates:
        raw = entry.get("bytes")
        lp = entry.get("logprob")
        if raw is None or lp is None:
            continue
        if not isinstance(raw, list) or not raw:
            continue
        key = bytes(int(b) for b in raw)
        if key not in by_bytes:
            by_bytes[key] = float(lp)
    if not by_bytes:
        raise RuntimeError(
            "Ollama returned logprobs without usable token byte arrays; "
            "check the server version and response payload")
    return by_bytes


class OllamaBackend:
    """Next-token log-probabilities from a running Ollama server's ``/api/generate`` API."""

    def __init__(self, base_url: str, model: str, tokenizer_name: str | None = None, *,
                 tokenizer: Any = None, top_logprobs: int = MAX_TOP_LOGPROBS,
                 workers: int = 1, timeout: float = 120.0):
        if not 1 <= int(top_logprobs) <= MAX_TOP_LOGPROBS:
            raise ValueError(
                f"Ollama caps top_logprobs at {MAX_TOP_LOGPROBS}; got {top_logprobs}")
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.source = tokenizer_name or model
        self.top_logprobs = int(top_logprobs)
        self.workers = max(1, int(workers))
        self.timeout = float(timeout)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.source)

    def _one(self, prompt_idx: int, prompt: str, ids: Sequence[int]) -> np.ndarray:
        if len(ids) > self.top_logprobs:
            raise LabelTokenError(
                f"prompt {prompt_idx}: requested {len(ids)} labels, which exceeds Ollama's "
                f"top_logprobs={self.top_logprobs}; for exact full-vocabulary scoring of the "
                "same model, use LlamaCppBackend on the Ollama GGUF blob")
        body = {
            "model": self.name,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "options": {"num_predict": 1, "temperature": 0.0},
        }
        req = urllib.request.Request(
            self.base_url + "/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.load(resp)

        by_bytes = _extract_byte_logprobs(out)
        req_bytes = [(int(tid), _token_bytes(self.tokenizer, int(tid))) for tid in ids]
        missing = [(tid, b) for tid, b in req_bytes if b not in by_bytes]
        if missing:
            missing_desc = ", ".join(
                f"{b.decode('utf-8', errors='replace')!r} (id={tid}, bytes={list(b)})"
                for tid, b in missing
            )
            raise LabelTokenError(
                f"prompt {prompt_idx}: Ollama returned no log-probability for label(s) "
                f"{missing_desc} (not in top {self.top_logprobs}); for exact full-vocabulary "
                "scoring of the same model, use LlamaCppBackend on the Ollama GGUF blob")
        return np.array([by_bytes[b] for _, b in req_bytes], dtype=np.float64)

    def next_token_logprobs(self, prompts: Sequence[str],
                            token_ids: Sequence[Sequence[int]]) -> List[np.ndarray]:
        prompts = list(prompts)
        token_ids = [list(ids) for ids in token_ids]
        if len(prompts) != len(token_ids):
            raise ValueError(f"prompts ({len(prompts)}) and token_ids ({len(token_ids)}) length mismatch")
        if self.workers == 1 or len(prompts) <= 1:
            return [self._one(i, p, ids) for i, (p, ids) in enumerate(zip(prompts, token_ids))]
        with cf.ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, range(len(prompts)), prompts, token_ids))
