"""Ollama ``/api/generate`` contract tests without a running Ollama server, a GPU, or transformers.

The stub answers with the response shape Ollama 0.40.x returns for ``/api/generate`` with
``raw=True``, ``stream=False``, ``logprobs=True``, ``top_logprobs=20`` and
``options={"num_predict": 1, "temperature": 0.0}``: ``logprobs[0]["top_logprobs"]`` holds
entries with ``token``, ``logprob`` and ``bytes`` (a list of ints).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List

import numpy as np
import pytest

from anyjev import Decider, Question
from anyjev.backends.fake import FakeTokenizer
from anyjev.readout import LabelTokenError


class _ByteStubTokenizer(FakeTokenizer):
    """Offline tokenizer extending FakeTokenizer with decode() and explicit id->text/piece maps."""

    def __init__(self, extra_tokens: Dict[int, str] | None = None,
                 pieces: Dict[int, str] | None = None):
        super().__init__()
        self._extra: Dict[int, str] = dict(extra_tokens or {})
        self._pieces: Dict[int, str] = dict(pieces or {})

    def decode(self, ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        tid = int(ids[0])
        if tid in self._extra:
            return self._extra[tid]
        return self.id_to_label(tid)

    def convert_ids_to_tokens(self, tid: int) -> str:
        tid = int(tid)
        if tid in self._pieces:
            return self._pieces[tid]
        return self.decode([tid])


def _make_response(entries: List[dict]) -> dict:
    first = dict(entries[0]) if entries else {"token": "", "logprob": 0.0, "bytes": []}
    first["top_logprobs"] = list(entries)
    return {
        "model": "qwen2.5:0.5b",
        "response": first.get("token", ""),
        "done": True,
        "logprobs": [first],
    }


REAL_SHAPE = _make_response([
    # deliberately out of requested order: B before A, plus an extra token C
    {"token": "B", "logprob": -1.5, "bytes": list(b"B")},
    {"token": "A", "logprob": -0.25, "bytes": list(b"A")},
    {"token": "C", "logprob": -4.0, "bytes": list(b"C")},
])


class _Stub(BaseHTTPRequestHandler):
    request_bodies: List[dict] = []
    request_paths: List[str] = []
    responses: List[dict] = [REAL_SHAPE]
    response_by_prompt: Dict[str, dict] = {}

    def do_POST(self):  # noqa: N802 - http.server's name
        idx = len(_Stub.request_bodies)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.request_bodies.append(body)
        _Stub.request_paths.append(self.path)
        prompt = body.get("prompt", "")
        if prompt in _Stub.response_by_prompt:
            resp = _Stub.response_by_prompt[prompt]
        else:
            resp = _Stub.responses[min(idx, len(_Stub.responses) - 1)]
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # keep test output clean
        pass


@pytest.fixture()
def stub():
    _Stub.request_bodies = []
    _Stub.request_paths = []
    _Stub.responses = [REAL_SHAPE]
    _Stub.response_by_prompt = {}
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _backend(url, tokenizer=None, **kwargs):
    from anyjev.backends.ollama import OllamaBackend

    tok = tokenizer if tokenizer is not None else _ByteStubTokenizer({41: "A", 42: "B", 43: "C"})
    return OllamaBackend(url, "qwen2.5:0.5b", "Qwen/Qwen2.5-0.5B-Instruct", tokenizer=tok, **kwargs)


def test_request_payload_and_byte_mapping_preserve_requested_order(stub):
    got = _backend(stub).next_token_logprobs(["rendered prompt"], [[41, 42]])

    assert _Stub.request_paths == ["/api/generate"]
    assert _Stub.request_bodies == [{
        "model": "qwen2.5:0.5b",
        "prompt": "rendered prompt",
        "raw": True,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 20,
        "options": {"num_predict": 1, "temperature": 0.0},
    }]
    np.testing.assert_allclose(got, [[-0.25, -1.5]])
    assert got[0].dtype == np.float64


def test_matches_by_bytes_not_decoded_string(stub):
    # Leading space vs bare label and multi-byte UTF-8: the server's `token` text is deliberately
    # misleading/ambiguous while `bytes` carries the ground truth.
    _Stub.responses = [_make_response([
        {"token": "A", "logprob": -0.3, "bytes": list(b"A")},
        {"token": "A", "logprob": -2.1, "bytes": list(b" A")},
        {"token": "?", "logprob": -0.9, "bytes": list("是".encode("utf-8"))},
    ])]
    tok = _ByteStubTokenizer(
        extra_tokens={10: "A", 11: "A", 12: "是"},
        # id 11 simulates SentencePiece single-token decode dropping leading space from "▁A"
        pieces={10: "A", 11: "\u2581A", 12: "是"},
    )
    got = _backend(stub, tokenizer=tok).next_token_logprobs(["p"], [[10, 11, 12]])
    np.testing.assert_allclose(got, [[-0.3, -2.1, -0.9]])


def test_missing_label_fails_closed_with_prompt_index_and_label(stub):
    # Prompt 0 succeeds (A, B present); prompt 1 is missing label D (id 44).
    _Stub.responses = [
        REAL_SHAPE,
        _make_response([
            {"token": "A", "logprob": -0.1, "bytes": list(b"A")},
            {"token": "B", "logprob": -2.4, "bytes": list(b"B")},
        ]),
    ]
    tok = _ByteStubTokenizer({41: "A", 42: "B", 44: "D"})
    with pytest.raises(LabelTokenError) as exc_info:
        _backend(stub, tokenizer=tok).next_token_logprobs(["p0", "p1"], [[41, 42], [41, 42, 44]])
    msg = str(exc_info.value)
    assert "prompt 1" in msg
    assert "'D'" in msg and "44" in msg


def test_missing_or_malformed_logprobs_raises_runtime_error(stub):
    _Stub.responses = [{"model": "qwen2.5:0.5b", "response": "A", "done": True}]
    with pytest.raises(RuntimeError, match="did not return token log-probabilities"):
        _backend(stub).next_token_logprobs(["p"], [[41]])

    _Stub.responses = [{"logprobs": [{"token": "A", "logprob": -0.1, "bytes": None, "top_logprobs": []}]}]
    with pytest.raises(RuntimeError, match="without usable token byte arrays"):
        _backend(stub).next_token_logprobs(["p"], [[41]])


def test_top_logprobs_cap_and_length_mismatch_validation(stub):
    from anyjev.backends.ollama import OllamaBackend

    tok = _ByteStubTokenizer({41: "A"})
    with pytest.raises(ValueError, match="caps top_logprobs at 20"):
        OllamaBackend(stub, "m", tokenizer=tok, top_logprobs=21)
    with pytest.raises(ValueError, match="caps top_logprobs at 20"):
        OllamaBackend(stub, "m", tokenizer=tok, top_logprobs=0)
    with pytest.raises(ValueError, match="length mismatch"):
        _backend(stub).next_token_logprobs(["p0", "p1"], [[41]])


def test_batches_preserve_order_with_multiple_workers(stub):
    _Stub.response_by_prompt = {
        "p0": _make_response([{"token": "A", "logprob": -0.1, "bytes": list(b"A")}]),
        "p1": _make_response([{"token": "B", "logprob": -0.8, "bytes": list(b"B")}]),
    }
    got = _backend(stub, workers=2).next_token_logprobs(["p0", "p1"], [[41], [42]])
    np.testing.assert_allclose(got[0], [-0.1])
    np.testing.assert_allclose(got[1], [-0.8])

    got_seq = _backend(stub, workers=1).next_token_logprobs(["p0", "p1"], [[41], [42]])
    np.testing.assert_allclose(got_seq[0], [-0.1])
    np.testing.assert_allclose(got_seq[1], [-0.8])


def test_tokenizer_loads_from_tokenizer_name_not_ollama_tag(monkeypatch):
    seen = []

    class _Auto:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            seen.append(name)
            return _ByteStubTokenizer()

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = _Auto
    monkeypatch.setitem(sys.modules, "transformers", fake)

    from anyjev.backends.ollama import OllamaBackend

    be = OllamaBackend("http://127.0.0.1:11434/", "qwen2.5:0.5b", "Qwen/Qwen2.5-0.5B-Instruct")
    assert (be.name, be.source, be.base_url) == (
        "qwen2.5:0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "http://127.0.0.1:11434",
    )
    assert seen == ["Qwen/Qwen2.5-0.5B-Instruct"]


def test_decider_raw_end_to_end_with_stub_ollama(stub):
    _Stub.responses = [_make_response([
        {"token": "A", "logprob": -0.2, "bytes": list(b"A")},
        {"token": "B", "logprob": -1.8, "bytes": list(b"B")},
    ])]
    be = _backend(stub, tokenizer=_ByteStubTokenizer())
    q = Question.choice("Which team?", ["billing", "technical"])
    decision = Decider(be, level="raw").decide("My card was charged twice.", [q])[0]
    assert decision.level == "raw"
    assert decision.answer == "billing"
    assert np.isclose(decision.probs.sum(), 1.0)


def test_label_ids_may_be_a_generator(stub):
    got = _backend(stub).next_token_logprobs((p for p in ["rendered prompt"]), [(i for i in [41, 42])])
    np.testing.assert_allclose(got, [[-0.25, -1.5]])


def test_more_labels_than_top_logprobs_fails_closed_without_request(stub):
    be = _backend(stub, top_logprobs=2)
    with pytest.raises(LabelTokenError, match="prompt 0: requested 3 labels"):
        be.next_token_logprobs(["p"], [[41, 42, 43]])
    assert _Stub.request_bodies == []


@pytest.mark.engine
def test_real_ollama_server_returns_requested_logprobs():
    base_url = os.environ.get("OLLAMA_BASE_URL")
    if not base_url:
        pytest.skip("set OLLAMA_BASE_URL to run the Ollama engine smoke test")
    model = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")
    tok_name = os.environ.get("OLLAMA_TOKENIZER", "Qwen/Qwen2.5-0.5B-Instruct")
    from anyjev.backends.ollama import OllamaBackend

    backend = OllamaBackend(base_url, model, tokenizer_name=tok_name)
    q = Question.choice("Which team handles this?", ["billing", "technical", "sales", "other"], name="route")
    dec = Decider(backend).decide("My card was charged twice.", [q], level="L0")["route"]
    assert dec.level == "L0" and abs(float(dec.probs.sum()) - 1.0) < 1e-6
