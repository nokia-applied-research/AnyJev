"""Backend parity & refusal-rate benchmark: OllamaBackend vs HFBackend on the same prompts.

    python scripts/ollama_parity.py --ollama-model qwen2.5:0.5b \
        --hf-model Qwen/Qwen2.5-0.5B-Instruct --base-url http://127.0.0.1:11434 \
        --device cpu --dtype float32 --json parity_ollama.json

Both sides receive the exact prompts rendered by the Hugging Face tokenizer and the same
label ids. Because Ollama's ``/api/generate`` endpoint caps ``top_logprobs`` at 20 and does
not restrict candidates to the label set, ``OllamaBackend`` fails closed with
``LabelTokenError`` whenever any label falls outside the top 20.

This script reports, **broken down by K** (number of options):
- refusal rate (fraction of prompts hitting ``LabelTokenError``),
- argmax agreement against ``HFBackend`` on answered prompts,
- max and mean ``|Δ|`` of the restricted log-softmax (and full-vocabulary log-probs) on
  answered prompts.

Because Ollama re-tokenizes the raw rendered text with the GGUF's own tokenizer, argmax
agreement and ``|Δ|`` also serve as the empirical check that the two tokenizers agree.
"""
from __future__ import annotations

import argparse
import json
import platform
import urllib.request
from typing import Any, Dict, List

import numpy as np

from anyjev import Question
from anyjev.readout import LabelTokenError, build_prompt, label_ids_for_perm, render_chat, resolve_labels
from anyjev.state import render_state


def lsm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def _ollama_version(base_url: str) -> str:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/version", timeout=5.0) as r:
            return str(json.load(r).get("version", "unknown"))
    except Exception:
        return "unknown"


def _build_suite() -> List[Question]:
    """Questions spanning K = 2, 4, 8, 16, 20, 24 to expose how refusal rate scales with K."""
    topics_24 = [
        "billing", "technical", "sales", "shipping", "returns", "account", "security",
        "privacy", "feedback", "enterprise", "partnerships", "press", "careers", "legal",
        "compliance", "onboarding", "integrations", "mobile", "hardware", "analytics",
        "localization", "accessibility", "training", "other",
    ]
    return [
        Question.noul("Is this message a complaint?"),                                       # K=2
        Question.choice("Which team handles this?", topics_24[:4]),                          # K=4
        Question.score("How urgent is this?", levels=["not", "low", "medium", "high"]),      # K=4
        Question.choice("Which department handles this?", topics_24[:8]),                    # K=8
        Question.choice("Which category fits best?", topics_24[:16]),                        # K=16
        Question.choice("Pick the closest queue.", topics_24[:20]),                          # K=20
        Question.choice("Assign the ticket queue.", topics_24[:24]),                         # K=24 (> cap)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-model", default="qwen2.5:0.5b", help="model tag served by Ollama")
    ap.add_argument("--hf-model", default="Qwen/Qwen2.5-0.5B-Instruct", help="reference Hugging Face model")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--top-logprobs", type=int, default=20)
    ap.add_argument("--json", default=None, help="optional path to write results + environment JSON")
    args = ap.parse_args()

    import torch
    import transformers

    from anyjev.backends.hf import HFBackend
    from anyjev.backends.ollama import OllamaBackend

    hf = HFBackend(args.hf_model, device=args.device, dtype=args.dtype, batch_size=8)
    ol = OllamaBackend(
        args.base_url, args.ollama_model, tokenizer=hf.tokenizer, top_logprobs=args.top_logprobs,
    )

    states = [
        "My card was charged twice.",
        "The app crashes on login.",
        "Do you offer bulk discounts?",
        "Thanks, all sorted now!",
        "URGENT: production is down for all users.",
    ]

    by_k: Dict[int, Dict[str, Any]] = {}
    for q in _build_suite():
        labels, base = resolve_labels(hf.tokenizer, q)
        perm = list(range(q.k))
        prompts = [
            render_chat(hf.tokenizer, build_prompt(render_state(s), q, perm, labels=labels))
            for s in states
        ]
        ids = [label_ids_for_perm(q, base, perm) for _ in states]
        expected = hf.next_token_logprobs(prompts, ids)

        bucket = by_k.setdefault(q.k, {
            "prompts": 0, "answered": 0, "refused": 0, "agree": 0,
            "restricted_diffs": [], "full_diffs": [],
        })
        for prompt, tids, exp in zip(prompts, ids, expected):
            bucket["prompts"] += 1
            try:
                got = ol.next_token_logprobs([prompt], [tids])[0]
            except LabelTokenError:
                bucket["refused"] += 1
                continue
            bucket["answered"] += 1
            bucket["agree"] += int(np.argmax(exp) == np.argmax(got))
            bucket["restricted_diffs"].append(float(np.max(np.abs(lsm(exp) - lsm(got)))))
            bucket["full_diffs"].append(float(np.max(np.abs(np.asarray(exp) - np.asarray(got)))))

    summary_by_k: Dict[str, Dict[str, Any]] = {}
    print(f"Ollama {args.ollama_model} vs HF {args.hf_model} (top_logprobs={args.top_logprobs})")
    header = (
        f"{'K':>3} | {'refused':>9} | {'refusal_rate':>12} | "
        f"{'argmax_agree':>12} | {'max|d_lsm|':>10} | {'mean|d_lsm|':>11}"
    )
    print(header)
    print("-" * 72)
    for k in sorted(by_k):
        b = by_k[k]
        rate = b["refused"] / b["prompts"] if b["prompts"] else 0.0
        max_r = max(b["restricted_diffs"]) if b["restricted_diffs"] else None
        mean_r = float(np.mean(b["restricted_diffs"])) if b["restricted_diffs"] else None
        max_f = max(b["full_diffs"]) if b["full_diffs"] else None
        agree_str = f"{b['agree']}/{b['answered']}" if b["answered"] else "n/a"
        max_str = f"{max_r:.4f}" if max_r is not None else "n/a"
        mean_str = f"{mean_r:.4f}" if mean_r is not None else "n/a"
        row = (
            f"{k:>3} | {b['refused']:>4}/{b['prompts']:<4} | {rate:>11.1%} | "
            f"{agree_str:>12} | {max_str:>10} | {mean_str:>11}"
        )
        print(row)
        summary_by_k[str(k)] = {
            "prompts": b["prompts"],
            "answered": b["answered"],
            "refused": b["refused"],
            "refusal_rate": rate,
            "argmax_agreement": b["agree"],
            "max_abs_diff_restricted": max_r,
            "mean_abs_diff_restricted": mean_r,
            "max_abs_diff_full_vocab": max_f,
        }

    if args.json:
        out = {
            "ollama_model": args.ollama_model,
            "hf_model": args.hf_model,
            "hf_device": args.device,
            "hf_dtype": args.dtype,
            "top_logprobs": args.top_logprobs,
            "by_k": summary_by_k,
            "env": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "ollama": _ollama_version(args.base_url),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
