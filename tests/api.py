"""
the http server on a tiny cpu model: the text and tokens the engine gives by
itself, whole and streamed, alone and many at once.

run: python tests/api.py [test names]
"""

import http.client
import json
import random
import threading
import time
from contextlib import contextmanager

from common import build, run_all
from engine import engine, late, mixed_requests
from load import TOK

from torchure.models.builder import build_model
from ummm import Request, SamplingParams
from ummm.server import TextStream, make_server
from ummm.text import LLM, TemplateChat

TEMPLATE = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"


def tiny():
    import torch
    torch.manual_seed(0)
    model = build_model("qwen3_dense", {
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "head_dim": 16,
        "vocab_size": 260, "ffn_dim": 128})
    model.init_weights(std=0.08)
    return model.eval()


@contextmanager
def serving(chat=True, stop_ids=(), max_len=128, **options):
    llm = LLM(engine(tiny(), max_len=max_len), TOK, stop_ids=stop_ids, name="tiny",
              chat=TemplateChat(TOK, TEMPLATE, {}) if chat else None)
    server = make_server(llm, port=0, **options)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield llm, server
    finally:
        server.shutdown()
        server.server_close()
        server.RequestHandlerClass.app.worker.close()


def ask(server, path, body=None, headers=None):
    c = http.client.HTTPConnection(*server.server_address, timeout=60)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body)
    c.request("GET" if body is None else "POST", path, data, headers or {})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if r.getheader("Content-Type") != "text/event-stream":
        return r.status, json.loads(raw)
    lines = [line.removeprefix("data: ") for line in raw.decode().split("\n\n") if line]
    assert lines.pop() == "[DONE]"
    return r.status, [json.loads(line) for line in lines]


def idle(server, seconds=20):
    worker, end = server.RequestHandlerClass.app.worker, time.time() + seconds
    while worker.pending or worker.engine.busy:
        assert time.time() < end, "a request never ended"
        time.sleep(0.01)


def test_on_token():
    """every token, once, in order, before its rollout: with reuse, moves and lag."""
    for name in ("qwen3", "kimi"):
        for lag in (0, 2):
            for slots in (1, 3, 16):
                e, seen = engine(build(name), max_slots=slots), {}
                e.on_token = lambda r, s, t, seen=seen: seen.setdefault((r, s), []).append(t)
                with late(lag):
                    for r in e.stream(mixed_requests()):
                        assert seen.pop((r.request, r.sample)) == r.tokens
                assert not seen


def test_text_stream():
    def run(text, stops=(), prompt="x", cut=None):
        ids, results = TOK.encode(text).ids[:cut], set()
        for size in (1, 2, 3, 100):         # the same text however tokens are grouped
            s = TextStream(TOK, TOK.encode(prompt).ids, list(stops))
            out = [s.push(*ids[at : at + size]) for at in range(0, len(ids), size)]
            assert "\ufffd" not in "".join(out)
            results.add(("".join(out) + s.finish(), s.stopped))
        (result,) = results
        return result

    # random bytes, mostly broken characters: the same text however tokens are grouped
    rng = random.Random(0)
    for _ in range(300):
        ids = [rng.randrange(TOK.get_vocab_size()) for _ in range(rng.randint(1, 40))]
        stops, texts = rng.choice(([], ["a"], ["\ufffd\ufffd"])), set()
        for most in (1, 1, 3, 12, 100):
            s, at, text = TextStream(TOK, [70], stops), 0, ""
            while at < len(ids):
                size = rng.randint(1, most)
                text += s.push(*ids[at : at + size])
                at += size
            texts.add((text + s.finish(), s.stopped))
        assert len(texts) == 1, (ids, texts)

    assert run("né 日本 🎄 ok") == ("né 日本 🎄 ok", False)
    assert run("日本", cut=-1) == ("日", False)
    assert run("one END two", ["END"]) == ("one ", True)
    assert run("one EN", ["END"]) == ("one EN", False)
    assert run("aab", ["ab"]) == ("a", True)
    assert run("a 終 b", ["zz", "終"]) == ("a ", True)
    # prompt ending mid-character and empty pushes must not drop text
    b = TOK.encode("日").ids
    s = TextStream(TOK, b[:1], [])
    assert s.push() == ""
    assert s.push(*b[1:]) + s.finish() == TOK.decode(b[1:])


def test_same_text():
    with serving() as (llm, server):
        ids = TOK.encode("hello").ids
        want = {}
        # the engine belongs to the worker now: compare with another one
        other = engine(tiny(), max_len=128)
        for seed in range(3):
            (r,) = other.generate([Request(ids, max_new_tokens=20, seed=seed,
                                           sampling=SamplingParams(0.8, top_k=30), stop_ids=())])
            s = TextStream(TOK, ids, [])
            want[seed] = "".join(map(s.push, r.tokens)) + s.finish()
        for seed, text in want.items():
            body = {"prompt": "hello", "max_tokens": 20, "seed": seed, "temperature": 0.8, "top_k": 30}
            status, whole = ask(server, "/v1/completions", body)
            assert status == 200 and whole["choices"][0]["text"] == text, whole
            assert whole["choices"][0]["finish_reason"] == "length"
            assert whole["usage"] == {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}
            _, events = ask(server, "/v1/completions", {
                **body, "stream": True, "stream_options": {"include_usage": True}})
            assert events[-1]["usage"] == whole["usage"]
            assert "".join(e["choices"][0]["text"] for e in events[:-1]) == text
            assert events[-2]["choices"][0]["finish_reason"] == "length"


def test_chat_stream():
    """LLM.chat_stream: the pieces are chat's text, and leaving early frees the engine."""
    llm = LLM(engine(tiny(), max_len=128), TOK, chat=TemplateChat(TOK, TEMPLATE, {}), name="tiny")
    turn = [{"role": "user", "content": "hi"}]
    for seed in range(4):
        options = {"max_new_tokens": 40, "temperature": 1.0, "seed": seed}
        whole = llm.chat(turn, **options)
        pieces = list(llm.chat_stream(turn, **options))
        assert "".join(pieces) == whole and len(pieces) > 1, (whole, pieces)
        stats = llm.stream_stats
        assert stats.tokens == 40 and 0 < stats.ttft < stats.seconds and stats.tps > 0, stats
        stop = whole[len(whole) // 2 :][:2]
        assert "".join(llm.chat_stream(turn, stop=stop, **options)) == llm.chat(turn, stop=stop, **options)
        assert not llm.engine.busy, "a stop string must cancel the rest"
        # a stop token is not text
        llm.stop_ids = (TOK.encode(whole).ids[-1],)
        assert "".join(llm.chat_stream(turn, **options)) == llm.chat(turn, **options)
        llm.stop_ids = ()
        early = llm.chat_stream(turn, **options)
        next(early)
        early.close()
        assert not llm.engine.busy and llm.engine.on_token is None
        assert llm.chat(turn, **options) == whole


def test_chat():
    with serving() as (llm, server):
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "max_tokens": 9, "temperature": 0, "n": 3}
        status, out = ask(server, "/v1/chat/completions", body)
        assert status == 200 and len({c["message"]["content"] for c in out["choices"]}) == 1, out
        assert out["usage"]["prompt_tokens"] == len("[user]hi")
        _, events = ask(server, "/v1/chat/completions", {**body, "stream": True})
        text = ["", "", ""]
        for e in events:
            (c,) = e["choices"]
            text[c["index"]] += c["delta"].get("content", "")
        assert text == [c["message"]["content"] for c in out["choices"]]
        # a stop string ends the answer and frees the slot
        full = text[0]
        stop = next(c for c in full if c.strip())
        _, out = ask(server, "/v1/chat/completions", {**body, "n": 1, "max_tokens": 100, "stop": stop})
        assert out["choices"][0]["message"]["content"] == full[: full.index(stop)]
        assert out["choices"][0]["finish_reason"] == "stop"
        idle(server)


def test_stop_id():
    ids = TOK.encode("hello").ids
    (r,) = engine(tiny(), max_len=128).generate(
        [Request(ids, max_new_tokens=12, sampling=SamplingParams(0), stop_ids=())])
    end = r.tokens[5]
    at = r.tokens.index(end)
    with serving(stop_ids=(end,)) as (_, server):
        _, out = ask(server, "/v1/completions", {"prompt": "hello", "max_tokens": 12, "temperature": 0})
        s = TextStream(TOK, ids, [])
        assert out["choices"][0]["text"] == "".join(map(s.push, r.tokens[:at])) + s.finish()
        assert out["choices"][0]["finish_reason"] == "stop"


def test_many_at_once():
    """more clients than slots; some leave early. nobody gets another's text."""
    with serving() as (_, server):
        def body(i):
            return {"prompt": f"client {i}", "max_tokens": 10 + i, "seed": i, "temperature": 1.0}

        want = [ask(server, "/v1/completions", body(i))[1]["choices"][0]["text"] for i in range(16)]
        got = {}

        def client(i):
            if i % 4 == 3:      # reads a little and hangs up
                c = http.client.HTTPConnection(*server.server_address, timeout=60)
                c.request("POST", "/v1/completions", json.dumps(
                    {**body(i), "max_tokens": 110, "stream": True}))
                c.getresponse().read(1)
                c.sock and c.sock.close()
                c.close()
                return
            _, events = ask(server, "/v1/completions", {**body(i), "stream": True})
            got[i] = "".join(e["choices"][0]["text"] for e in events)

        threads = [threading.Thread(target=client, args=(i,)) for i in range(16)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert got == {i: want[i] for i in range(16) if i % 4 != 3}
        idle(server)


def test_errors():
    with serving(chat=False, api_key="secret", max_waiting=2) as (llm, server):
        key = {"Authorization": "Bearer secret"}
        ok = {"prompt": "x", "max_tokens": 2}

        def refused(body, *words, status=400, path="/v1/completions", headers=key):
            code, out = ask(server, path, body, headers)
            assert code == status, (code, out)
            assert all(w in out["error"]["message"] for w in words), out

        refused(ok, "key", status=401, headers={})
        refused(None, "key", status=401, headers={}, path="/v1/models")
        refused(ok, "no such path", status=404, path="/v1/nothing")
        refused(b"{nope", "json")
        refused(b"[1]", "object")
        refused({"max_tokens": 3}, "prompt")
        refused({**ok, "tools": [{"type": "function"}]}, "tools")
        refused({**ok, "presence_penalty": 0.5}, "presence_penalty")
        refused({**ok, "presence_penalty": False}, "presence_penalty")
        refused({**ok, "repetition_penalty": True}, "repetition_penalty")
        refused({**ok, "logprobs": 0}, "logprobs")
        refused({**ok, "stream": True, "stream_options": "bad"}, "stream_options")
        refused({**ok, "temperature": "hot"}, "temperature")
        refused({**ok, "temperature": -1}, "temperature")
        refused({**ok, "n": 0}, "n must be")
        refused({**ok, "n": 10**9}, "n must be")
        refused({**ok, "max_tokens": 0}, "at least 1")
        refused(b'{"prompt": "x", "temperature": NaN}', "temperature")
        refused(b'{"prompt": "x", "max_tokens": Infinity}', "max_tokens")
        refused({**ok, "max_tokens": 500}, "context of 128")
        refused({"prompt": [999]}, "vocabulary")
        refused({"prompt": "x" * 200}, "200 tokens")
        refused({"messages": [{"role": "user", "content": "x"}]}, "chat template",
                path="/v1/chat/completions")
        assert ask(server, "/health")[0] == 200     # needs no key
        assert ask(server, "/v1/models", headers=key)[1]["data"][0]["id"] == "tiny"
        assert ask(server, "/v1/completions", {**ok, "presence_penalty": 0, "user": "me"}, key)[0] == 200
        assert ask(server, "/v1/completions", {**ok, "presence_penalty": 0.0}, key)[0] == 200
        idle(server)

        # an engine that fails answers everyone, and works again afterwards
        step, llm.engine.runner.step = llm.engine.runner.step, None
        refused({**ok, "max_tokens": 9}, "TypeError", status=500)
        llm.engine.runner.step = step
        assert ask(server, "/v1/completions", ok, key)[0] == 200
        idle(server)
        worker = server.RequestHandlerClass.app.worker
        worker.pending += 2
        refused(ok, "already waiting", status=503)
        worker.pending -= 2


if __name__ == "__main__":
    run_all(globals())
