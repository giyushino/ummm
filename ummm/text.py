"""
text in, text out: a thin layer over the engine, which only knows token ids.

what is the model's own comes from its repo: how a conversation is rendered,
which tokens end a turn, how it likes to be sampled. rl should not go through
here: those defaults often filter with top-k / top-p, and then the recorded
logprobs are not the probabilities the tokens were drawn with.
"""

import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from torchure.dataloader.chat import FORMATS, InvalidConversation, compile_template
from torchure.inference.chat import cut_at

from ummm.request import Request, Rollout, SamplingParams


class TemplateChat:
    """conversations through a repo's own jinja template (rendered sandboxed)."""

    def __init__(self, tokenizer, template: str, special_tokens: dict[str, str]):
        self.tokenizer = tokenizer
        self.template = compile_template(template)
        self.special_tokens = special_tokens    # bos_token, eos_token, ...: templates use them
        self.reserved = [t.content for t in tokenizer.get_added_tokens_decoder().values()
                         if t.special]

    def encode(self, messages: list[dict], **options) -> list[int]:
        """token ids of the conversation so far, ending in the open assistant turn."""
        messages, _ = FORMATS["openai"](messages)
        # a control token typed into a message would be encoded as the real
        # one, and could end the turn or open another role's
        for message in messages:
            for token in self.reserved:
                if token in message["content"]:
                    raise InvalidConversation(f"{token!r} (a control token) inside message content")
        text = self.template.render(
            messages=messages, add_generation_prompt=True, **self.special_tokens, **options)
        # the template already wrote bos
        return self.tokenizer.encode(text, add_special_tokens=False).ids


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

    def _piece(self, last: bool, cut: bool = True) -> str:
        head = self.tokenizer.decode(self.ids[self.base : self.read])
        full = self.tokenizer.decode(self.ids[self.base :])
        if last:
            if cut:
                full = full.rstrip("\ufffd")    # half a character, cut by the token limit
        elif full.endswith("\ufffd") and self.waits < 8:
            self.waits += 1
            return ""
        self.waits = 0
        if full.startswith(head):
            piece = full[len(head):]
        else:
            piece = self.tokenizer.decode(self.ids[self.read :])
            if last and cut:
                piece = piece.rstrip("\ufffd")
        self.base, self.read = self.read, len(self.ids)
        return piece

    def push(self, *tokens: int) -> str:
        """the text depends on the tokens alone, not on how they are split into pushes."""
        if not tokens:
            return ""
        if len(tokens) > 1:
            text = self.tokenizer.decode([*self.ids[self.base :], *tokens])
            if "\ufffd" in text:        # broken characters: how long to wait is counted in tokens
                return "".join([self.push(t) for t in tokens])
        self.ids += tokens
        return self._out(self._piece(False), False)

    def finish(self, cut: bool = True) -> str:
        """cut: the token limit ended it, maybe inside a character."""
        return "" if self.stopped else self._out(self._piece(True, cut), True)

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


@dataclass
class StreamStats:
    """how fast one streamed answer came; kept up to date while it does."""
    tokens: int = 0             # generated, with the stop token
    ttft: float | None = None   # seconds from the request to its first token
    seconds: float = 0.0        # and to its latest

    @property
    def tps(self) -> float | None:
        """tokens per second after the first, so without the prompt's time."""
        if self.tokens < 2 or self.seconds <= self.ttft:
            return None
        return (self.tokens - 1) / (self.seconds - self.ttft)


class LLM:
    """
        llm = ummm.load("Qwen/Qwen3-0.6B")
        llm.generate("The capital of France is")
        llm.chat([{"role": "user", "content": "hi"}])

    chat: an object with encode(messages) -> token ids, or None for a model
    without a chat format. sampling: what calls that don't say get.
    """

    def __init__(self, engine, tokenizer, *, chat=None, sampling: SamplingParams | None = None,
                 stop_ids: Sequence[int] = (), name: str = "model"):
        self.engine = engine
        self.tokenizer = tokenizer
        self.chat_format = chat
        self.sampling = sampling or SamplingParams()
        self.stop_ids = tuple(stop_ids)
        self.name = name
        self.stream_stats = StreamStats()     # of the latest chat_stream

    def generate(self, prompts: str | Sequence[str], *, n: int = 1,
                 max_new_tokens: int | None = 256, **options):
        """
        continue text. one prompt gives a str, a list of them a list; with
        n > 1 each prompt gives a list of n. the prompt is not repeated.

        options: temperature, top_k, top_p (default: the model repo's), stop
        (a string or several: cut there), seed (default: a new one each call).
        max_new_tokens None = as many as max_len leaves room for.
        """
        single = isinstance(prompts, str)
        texts = [prompts] if single else list(prompts)
        # as the tokenizer does by itself: llama's adds bos
        ids = [self.tokenizer.encode(text).ids for text in texts]
        out = self._run(ids, n=n, max_new_tokens=max_new_tokens, **options)
        return out[0] if single else out

    def chat(self, messages: Sequence, *, n: int = 1, max_new_tokens: int | None = None,
             template_options: dict | None = None, **options):
        """
        the assistant's next message for one conversation (a list of {role,
        content}) or a list of conversations; otherwise as `generate`.
        template_options go to the chat template, e.g. {"enable_thinking": False}.
        """
        if self.chat_format is None:
            raise ValueError(f"{self.name} has no chat template: it is a base model, use generate()")
        single = bool(messages) and isinstance(messages[0], dict)
        batch = [messages] if single else messages
        ids = [self.chat_format.encode(list(m), **(template_options or {})) for m in batch]
        out = self._run(ids, n=n, max_new_tokens=max_new_tokens, **options)
        return out[0] if single else out

    def chat_stream(self, messages: Sequence[dict], *, max_new_tokens: int | None = None,
                    template_options: dict | None = None, **options) -> Iterator[str]:
        """
        `chat` for one conversation, as pieces of text while they are generated.
        dropping the iterator cancels the rest. the engine must have nothing else to do.
        `stream_stats` has its time to first token and tokens per second.
        """
        if self.chat_format is None:
            raise ValueError(f"{self.name} has no chat template: it is a base model, use generate()")
        ids = self.chat_format.encode(list(messages), **(template_options or {}))
        [request], stops = self._requests([ids], n=1, max_new_tokens=max_new_tokens, **options)
        return self._stream(request, stops)

    def _stream(self, request: Request, stops: list[str]) -> Iterator[str]:
        engine, tokens = self.engine, []
        if engine.busy:
            raise RuntimeError("can't stream while other requests are running")
        text = TextStream(self.tokenizer, list(request.prompt_ids), stops)
        before, engine.on_token = engine.on_token, lambda _, sample, token: tokens.append(token)
        index, stats, done = None, StreamStats(), []
        self.stream_stats, began = stats, time.perf_counter()
        try:
            index = engine.submit(request)
            while engine.busy and not text.stopped:
                done += engine.step()
                if tokens:
                    stats.tokens += len(tokens)
                    stats.seconds = time.perf_counter() - began
                    if stats.ttft is None:
                        stats.ttft = stats.seconds
                piece = text.push(*(t for t in tokens if t not in request.stop_ids)) if tokens else ""
                tokens.clear()
                if piece:
                    yield piece
            if piece := text.finish(cut=not done or done[0].finish_reason == "length"):
                yield piece
        finally:
            engine.on_token = before
            if index is not None:
                engine.cancel(index)    # nothing, if it has finished

    def _requests(self, ids: list[list[int]], *, n: int, max_new_tokens: int | None,
                  temperature: float | None = None, top_k: int | None = None,
                  top_p: float | None = None, stop: str | Sequence[str] = (),
                  seed: int | None = None) -> tuple[list[Request], list[str]]:
        default = self.sampling
        sampling = SamplingParams(
            default.temperature if temperature is None else temperature,
            default.top_k if top_k is None else top_k,
            default.top_p if top_p is None else top_p,
        )
        stops = [stop] if isinstance(stop, str) else list(stop)
        draws = random.Random(seed)     # one stream per prompt: equal prompts differ
        requests = []
        for i, prompt in enumerate(ids):
            room = self.engine.max_len - len(prompt)
            if not prompt:
                raise ValueError(f"prompt {i} is empty: it encodes to no tokens")
            if room < 1:
                raise ValueError(f"prompt {i} has {len(prompt)} tokens, max_len is "
                                 f"{self.engine.max_len}: load with a larger max_len")
            requests.append(Request(
                prompt, n=n, max_new_tokens=room if max_new_tokens is None else max_new_tokens,
                sampling=sampling, seed=draws.getrandbits(62), stop_ids=self.stop_ids,
            ))
        return requests, stops

    def _run(self, ids: list[list[int]], *, n: int, **options) -> list:
        requests, stops = self._requests(ids, n=n, **options)
        # request order, then sample order
        texts = [self._text(r, stops) for r in self.engine.generate(requests)]
        if n == 1:
            return texts
        return [texts[at:at + n] for at in range(0, len(texts), n)]

    def _text(self, rollout: Rollout, stops: list[str]) -> str:
        tokens, prompt = rollout.tokens, list(rollout.prompt_ids)
        if rollout.finish_reason == "stop":
            tokens = tokens[:-1]
        # decoded with the prompt and in one piece: characters can span tokens,
        # and some decoders drop the space of whatever comes first
        head, full = self.tokenizer.decode(prompt), self.tokenizer.decode(prompt + tokens)
        text = full[len(head):] if full.startswith(head) else self.tokenizer.decode(tokens)
        if rollout.finish_reason == "length":
            text = text.rstrip("\ufffd")    # half a character, cut by the token limit
        return cut_at(text, stops)[0]
