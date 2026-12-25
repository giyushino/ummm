"""
an http server that speaks the openai api, on the standard library alone.

    ummm serve --model Qwen/Qwen3-0.6B
    curl localhost:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "hi"}]}'

one thread owns the engine; each connection has its own, which turns json into
a Request, waits for tokens on a queue and turns them back into text. what a
client asks for that would change the answer and isn't supported is an error,
never ignored.
"""

import contextvars
import hmac
import json
import math
import queue
import random
import select
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ummm.request import Request, SamplingParams
from ummm.text import LLM

MAX_BODY = 64 * 2**20
MAX_SAMPLES = 256       # `n` of one request
# with more requests than FEW running, a client gets its tokens in bursts this many
# seconds apart: waking a thread for each token would take python from the engine
FEW, BURST = 4, 0.03
# fields that change the output, and the values that ask for nothing
UNSUPPORTED = {
    "logprobs": (None, False), "top_logprobs": (None, 0), "tools": (None, []),
    "functions": (None, []), "response_format": (None, {"type": "text"}),
    "presence_penalty": (None, 0), "frequency_penalty": (None, 0),
    "repetition_penalty": (None, 1), "logit_bias": (None, {}), "echo": (None, False),
    "suffix": (None, ""), "best_of": (None, 1), "min_p": (None, 0),
}


class BadRequest(ValueError):
    """the client's mistake; its text is the answer."""


class Overloaded(RuntimeError):
    pass


@dataclass(eq=False)
class Call:
    """one request on its way through the engine."""
    request: Request
    # lists of (sample, token) and, at a sample's end, (sample, "stop" | "length");
    # or an exception
    events: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    burst: list[tuple[int, int | str]] = field(default_factory=list)    # not sent yet
    sent: float = 0.0       # when the last burst was
    index: int | None = None
    dropped: bool = False


class Worker:
    """the one thread that touches the engine."""

    def __init__(self, engine, max_waiting: int = 1024):
        self.engine, self.max_waiting = engine, max_waiting
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.calls: dict[int, Call] = {}
        self.pending = 0        # accepted, not finished
        self.lock = threading.Lock()
        engine.on_token = self._token
        # (a new thread starts without torch.compile's settings of this one)
        context = contextvars.copy_context()
        self.thread = threading.Thread(target=context.run, args=(self._loop,), daemon=True)
        self.thread.start()

    def submit(self, request: Request) -> Call:
        with self.lock:
            if self.pending >= self.max_waiting:
                raise Overloaded(f"{self.pending} requests are already waiting or running")
            self.pending += 1
        call = Call(request)
        self.inbox.put(call)
        return call

    def cancel(self, call: Call) -> None:
        """nobody reads its events any more."""
        call.dropped = True
        self.inbox.put(call)

    def close(self) -> None:
        self.inbox.put(None)
        self.thread.join()

    def _token(self, index: int, sample: int, token: int) -> None:
        if (call := self.calls.get(index)) is not None:
            call.burst.append((sample, token))

    @staticmethod
    def _send(call: Call, now: float) -> None:
        if call.burst:
            call.events.put(call.burst)
            call.burst, call.sent = [], now

    def _forget(self, call: Call) -> None:
        self.calls.pop(call.index, None)
        with self.lock:
            self.pending -= 1

    def _take(self, call: Call) -> None:
        if call.dropped:
            if call.index is None:
                call.index = -1             # cancelled before it started
                self._forget(call)
            elif call.index in self.calls:
                self.engine.cancel(call.index)
                self._forget(call)
            return
        try:
            call.index = self.engine.submit(call.request)
        except Exception as error:
            call.index = -1
            self._forget(call)
            call.events.put(BadRequest(str(error)) if isinstance(error, ValueError) else error)
        else:
            self.calls[call.index] = call

    def _loop(self) -> None:
        left: dict[int, int] = {}       # samples to come
        while True:
            # wait only when there is nothing to run
            while not self.inbox.empty() or not self.engine.busy:
                call = self.inbox.get()
                if call is None:
                    return
                self._take(call)
            try:
                done = self.engine.step()
            except Exception as error:
                # the engine has dropped everything and can go on
                left.clear()
                for call in list(self.calls.values()):
                    self._forget(call)
                    call.events.put(error)
                continue
            for r in done:
                call = self.calls.get(r.request)
                if call is None:
                    left.pop(r.request, None)
                    continue
                call.burst.append((r.sample, r.finish_reason))
                left[r.request] = left.get(r.request, call.request.n) - 1
                if not left[r.request]:
                    del left[r.request]
                    self._send(call, 0.0)
                    self._forget(call)
            now = time.monotonic()
            wait = BURST if len(self.calls) > FEW else 0.0
            for call in self.calls.values():
                if call.burst and now - call.sent >= wait:
                    self._send(call, now)


class TextStream:
    """
    the text of one sample, a few tokens at a time. characters can span tokens, and
    some decoders drop the space of whatever comes first, so a piece is the
    difference between two decodings of the last few tokens.
    """

    def __init__(self, tokenizer, prompt: list[int], stops: list[str]):
        self.tokenizer, self.stops = tokenizer, stops
        self.ids = list(prompt[-8:])
        self.base = 0                   # the window decoded starts here,
        self.read = len(self.ids)       # and up to here its text is out
        self.held = ""                  # may be the start of a stop string
        self.stopped = False
        self.waits = 0                  # tokens since one ended inside a character

    def _piece(self, last: bool) -> str:
        head = self.tokenizer.decode(self.ids[self.base : self.read])
        full = self.tokenizer.decode(self.ids[self.base :])
        if last:
            full = full.rstrip("\ufffd")    # half a character, cut by the token limit
        elif full.endswith("\ufffd") and self.waits < 8:
            self.waits += 1
            return ""
        self.waits = 0
        self.base, self.read = self.read, len(self.ids)
        return full[len(head):]

    def push(self, *tokens: int) -> str:
        """the text depends on the tokens alone, not on how they are split into pushes."""
        if len(tokens) > 1:
            text = self.tokenizer.decode([*self.ids[self.base :], *tokens])
            if "\ufffd" in text:        # broken characters: how long to wait is counted in tokens
                return "".join([self.push(t) for t in tokens])
        self.ids += tokens
        return self._out(self._piece(False), False)

    def finish(self) -> str:
        return "" if self.stopped else self._out(self._piece(True), True)

    def _out(self, piece: str, last: bool) -> str:
        if self.stopped:
            return ""
        text = self.held + piece
        at = min((i for s in self.stops if (i := text.find(s)) >= 0), default=-1)
        if at >= 0:
            self.stopped, self.held = True, ""
            return text[:at]
        keep = 0 if last else max(
            (n for s in self.stops for n in range(1, len(s)) if text.endswith(s[:n])), default=0)
        self.held = text[len(text) - keep:]
        return text[: len(text) - keep]


def _number(body: dict, name: str, default, kind=float):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            not math.isfinite(value) or (kind is int and value != int(value))):
        raise BadRequest(f"{name} must be {'an integer' if kind is int else 'a number'}, not {value!r}")
    return kind(value)


def _messages(messages) -> list[dict]:
    """content given as a list of text parts becomes one string."""
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("messages must be a list of {role, content}")
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
                raise BadRequest("only text content is supported")
            m = {**m, "content": "".join(str(p.get("text", "")) for p in content)}
        out.append(m)
    return out


class App:
    """json in, json or a stream of it out; knows nothing of http."""

    def __init__(self, llm: LLM, max_waiting: int = 1024):
        self.llm, self.worker = llm, Worker(llm.engine, max_waiting)
        self.created = int(time.time())

    def models(self) -> dict:
        return {"object": "list", "data": [{
            "id": self.llm.name, "object": "model", "created": self.created, "owned_by": "ummm",
            "max_model_len": self.llm.engine.max_len}]}

    def parse(self, body: dict, chat: bool) -> tuple[Request, list[str]]:
        for name, neutral in UNSUPPORTED.items():
            if name in body and body[name] not in neutral:
                raise BadRequest(f"{name} is not supported")
        llm, limit = self.llm, self.llm.engine.max_len
        if chat:
            if llm.chat_format is None:
                raise BadRequest(f"{llm.name} has no chat template: use /v1/completions")
            options = body.get("chat_template_kwargs") or {}
            if not isinstance(options, dict):
                raise BadRequest("chat_template_kwargs must be an object")
            try:
                ids = llm.chat_format.encode(_messages(body.get("messages")), **options)
            except (ValueError, TypeError) as error:
                raise BadRequest(str(error)) from None
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
                prompt = prompt[0]
            if isinstance(prompt, str):
                ids = llm.tokenizer.encode(prompt).ids
            elif isinstance(prompt, list) and all(type(i) is int for i in prompt):
                ids = prompt
            else:
                raise BadRequest("prompt must be one string or one list of token ids")
        if not ids:
            raise BadRequest("the prompt is empty")
        room = limit - len(ids)
        if room < 1:
            raise BadRequest(f"the prompt has {len(ids)} tokens and the context is {limit}")
        most = _number(body, "max_completion_tokens", _number(body, "max_tokens", None, int), int)
        if most is None:
            most = room if chat else min(room, 256)
        elif most < 1:
            raise BadRequest(f"max_tokens must be at least 1, not {most}")
        elif most > room:
            raise BadRequest(f"{len(ids)} prompt tokens + {most} new ones exceed the context of {limit}")
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops):
            raise BadRequest("stop must be a string or a list of them")
        default = llm.sampling
        try:
            sampling = SamplingParams(
                _number(body, "temperature", default.temperature),
                _number(body, "top_k", default.top_k, int), _number(body, "top_p", default.top_p))
        except ValueError as error:
            raise BadRequest(str(error)) from None
        n = _number(body, "n", 1, int)
        if not 1 <= n <= MAX_SAMPLES:
            raise BadRequest(f"n must be from 1 to {MAX_SAMPLES}, not {n}")
        seed = _number(body, "seed", None, int)
        return Request(ids, n=n, max_new_tokens=most, sampling=sampling,
                       seed=random.getrandbits(62) if seed is None else seed,
                       stop_ids=llm.stop_ids), stops

    def pieces(self, call: Call, stops: list[str], alive=lambda: True) -> Iterator[tuple]:
        """
        (sample, text, None) as text comes, (sample, text, reason) at a sample's
        end and last (None, tokens generated, None). dropping the iterator
        cancels the request; so does alive() turning false.
        """
        r, engine_done = call.request, False
        streams = [TextStream(self.llm.tokenizer, list(r.prompt_ids), stops) for _ in range(r.n)]
        open_, count = set(range(r.n)), 0
        ended = 0
        try:
            while open_:
                try:
                    burst = call.events.get(timeout=1.0)
                except queue.Empty:
                    if not alive():
                        return
                    continue
                if isinstance(burst, Exception):
                    engine_done = True
                    raise burst
                # what each sample got: its tokens, and why it ended if it did
                got: dict[int, tuple[list[int], list[str]]] = {}
                for sample, what in burst:
                    got.setdefault(sample, ([], []))[isinstance(what, str)].append(what)
                ended += sum(len(reasons) for _, reasons in got.values())
                engine_done = ended == r.n
                for sample, (tokens, reasons) in got.items():
                    if sample not in open_:
                        continue
                    count += len(tokens)
                    stream = streams[sample]
                    text = stream.push(*(t for t in tokens if t not in r.stop_ids))
                    if reasons:
                        text += stream.finish()
                    if stream.stopped or reasons:
                        open_.remove(sample)
                        yield sample, text, "stop" if stream.stopped else reasons[0]
                    elif text:
                        yield sample, text, None
            yield None, count, None
        finally:
            if not engine_done:
                self.worker.cancel(call)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "ummm", ""
    disable_nagle_algorithm = True      # or a token waits for the last one's ack
    timeout = 600                       # an idle connection gives its thread back
    app: App
    api_key: str | None = None

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, value: dict) -> None:
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        # (part of the body may be unread, so the connection can't be used again)
        self.close_connection = True
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind, "code": status}})

    def _allowed(self) -> bool:
        given = self.headers.get("Authorization", "")
        if self.api_key is None or hmac.compare_digest(
                given.encode(), f"Bearer {self.api_key}".encode()):
            return True
        self._error(401, "wrong or missing api key")
        return False

    def do_GET(self) -> None:
        path = self.path.partition("?")[0].rstrip("/")
        if path == "/health":
            alive = self.app.worker.thread.is_alive()
            self._json(200 if alive else 503, {"status": "ok" if alive else "engine stopped"})
        elif path == "/v1/models":
            if self._allowed():
                self._json(200, self.app.models())
        else:
            self._error(404, f"no such path: {path}")

    def do_POST(self) -> None:
        path = self.path.partition("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/v1/completions"):
            return self._error(404, f"no such path: {path}")
        if not self._allowed():
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(411, "a Content-Length is needed")
        if not 0 <= size <= MAX_BODY:
            return self._error(413, f"the body may have {MAX_BODY} bytes")
        started = False
        try:
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError as error:
                raise BadRequest(f"the body is not json: {error}") from None
            if not isinstance(body, dict):
                raise BadRequest("the body must be a json object")
            chat = path == "/v1/chat/completions"
            request, stops = self.app.parse(body, chat)
            call = self.app.worker.submit(request)
            pieces = self.app.pieces(call, stops, self._connected)
            head = {"id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}",
                    "created": int(time.time()), "model": self.app.llm.name}
            if not body.get("stream"):
                self._json(200, self._whole(head, chat, request, pieces))
                return
            first = next(pieces)        # a refused request still gets its status
            started = True
            usage = bool((body.get("stream_options") or {}).get("include_usage"))
            self._stream(head, chat, request, first, pieces, usage)
        except (BrokenPipeError, ConnectionResetError, StopIteration):
            self.close_connection = True        # the client left; `pieces` cancels
        except BadRequest as error:
            self._error(400, str(error))
        except Overloaded as error:
            self._error(503, str(error))
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            if started:
                self._event({"error": {"message": message, "type": "server_error", "code": 500}})
            else:
                self._error(500, message)

    def _connected(self) -> bool:
        ready, _, _ = select.select([self.connection], [], [], 0)
        try:
            return not ready or bool(self.connection.recv(1, socket.MSG_PEEK))
        except OSError:
            return False

    @staticmethod
    def _usage(request: Request, count: int) -> dict:
        prompt = len(request.prompt_ids)
        return {"prompt_tokens": prompt, "completion_tokens": count, "total_tokens": prompt + count}

    def _whole(self, head: dict, chat: bool, request: Request, pieces) -> dict:
        texts, reasons, count = [""] * request.n, [None] * request.n, None
        for sample, text, reason in pieces:
            if sample is None:
                count = text
            else:
                texts[sample] += text
                reasons[sample] = reason
        if count is None:
            raise BrokenPipeError
        return {**head, "object": "chat.completion" if chat else "text_completion", "choices": [
            {"index": i, "finish_reason": reason, "logprobs": None,
             **({"message": {"role": "assistant", "content": text}} if chat else {"text": text})}
            for i, (text, reason) in enumerate(zip(texts, reasons, strict=True))],
            "usage": self._usage(request, count)}

    def _event(self, value: dict | str) -> None:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        self.wfile.write(f"data: {text}\n\n".encode())

    def _stream(self, head: dict, chat: bool, request: Request, first, pieces, usage: bool) -> None:
        self.close_connection = True        # its end is the end of the stream
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        head["object"] = "chat.completion.chunk" if chat else "text_completion"

        def choice(i, text, reason, **more):
            body = {"delta": {**more, **({"content": text} if text else {})}} if chat else {"text": text}
            return {**head, "choices": [{"index": i, "finish_reason": reason, "logprobs": None, **body}]}

        try:
            if chat:
                for i in range(request.n):
                    self._event(choice(i, "", None, role="assistant"))
            item = first
            while item is not None:
                sample, text, reason = item
                if sample is not None:
                    self._event(choice(sample, text, reason))
                elif usage:
                    self._event({**head, "choices": [], "usage": self._usage(request, text)})
                item = next(pieces, None)
            self._event("[DONE]")
        finally:
            pieces.close()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


def make_server(llm: LLM, host: str = "127.0.0.1", port: int = 8000, *,
                api_key: str | None = None, max_waiting: int = 1024) -> ThreadingHTTPServer:
    """ready to `serve_forever()`. port 0 picks a free one: see .server_address."""
    # the port first: a taken one should fail before the engine has a thread
    server = _Server((host, port), type("Bound", (Handler,), {"api_key": api_key}))
    server.RequestHandlerClass.app = App(llm, max_waiting)
    return server


def serve(llm: LLM, host: str = "127.0.0.1", port: int = 8000, **options) -> None:
    server = make_server(llm, host, port, **options)
    print(f"{llm.name} at http://{host}:{server.server_address[1]}/v1  (ctrl-c stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        server.RequestHandlerClass.app.worker.close()
