"""
the standalone layer (ummm/load.py, text.py, cli.py) on tiny cpu models. no
network.

run: uv run tests/load.py [--repo Qwen/Qwen3-0.6B]    (--repo: also the real thing)

  text     a scripted engine: characters split across tokens, stop strings,
           n > 1, per-prompt seeds, the room left by max_len, control tokens
           inside messages
  load     an exported qwen3 and llama (3.1 rope) load by directory and greedy
           text equals the uncached forward's; repo defaults are picked up
  refuse   an unsupported family, before its weights are looked for
  train    a torchure checkpoint gives the same text as its weights
  cli      generate over a mixed file of prompts
"""

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from torchure.checkpoint.checkpointer import Checkpointer
from torchure.dataloader.chat import InvalidConversation
from torchure.inference.chat import generate_ids
from torchure.inference.hf_export import export_hf
from torchure.models.builder import build_model
from torchure.models.hf_import import UnsupportedModel
from torchure.utils import checkpoint_dir

import ummm
from ummm.cli import main as cli
from ummm.load import load, load_checkpoint
from ummm.request import Rollout, SamplingParams
from ummm.text import LLM, TemplateChat

SPECIALS = ["<|endoftext|>", "<|fim_pad|>", "<|im_start|>", "<|im_end|>"]
CONFIGS = {
    "qwen3_dense": {"num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
                    "head_dim": 16, "vocab_size": 260, "ffn_dim": 128},
    "llama3": {"num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
               "vocab_size": 260, "ffn_dim": 128, "tie_embeddings": True, "rope_scaling": {
                   "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                   "original_max": 16}},
}


def byte_tokenizer() -> Tokenizer:
    """one token per utf-8 byte, so any non-ascii character spans several."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS)
    return tok


TOK = byte_tokenizer()
END = TOK.token_to_id("<|im_end|>")


def raises(kind, fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except kind as exc:
        return str(exc)
    raise AssertionError(f"expected {kind.__name__}")


class Scripted:
    """an engine that answers with the given token lists, in turn."""
    max_len = 64

    def __init__(self, *answers: list[int]):
        self.answers = list(answers)
        self.requests = []

    def generate(self, requests):
        self.requests += requests
        out = []
        for i, r in enumerate(requests):
            for j in range(r.n):
                tokens = self.answers.pop(0)
                reason = "stop" if tokens[-1] in r.stop_ids else "length"
                out.append(Rollout(i, j, list(r.prompt_ids), tokens, [0.0] * len(tokens), reason, 0))
        return out


def encode(text: str) -> list[int]:
    return TOK.encode(text).ids


def test_text():
    def llm(*answers, **kwargs):
        return LLM(Scripted(*answers), TOK, stop_ids=[END], **kwargs)

    assert llm([*encode("né 日本"), END]).generate("x") == "né 日本"
    # a prompt ending in the middle of a word, an answer ending mid-character
    assert llm(encode("日")[:2]).generate("日本") == ""
    assert llm(encode("a日")[:-1]).generate("日本") == "a"
    # the stop string is cut with what follows, wherever its tokens fall
    assert llm(encode("one\n\ntwo")).generate("x", stop="\n\n") == "one"
    assert llm(encode("one 終two")).generate("x", stop=["zzz", "終"]) == "one "

    batch = llm(*(encode(c) for c in "abcd"))
    assert batch.generate(["x", "x"], n=2, temperature=0.5, seed=3) == [["a", "b"], ["c", "d"]]
    first, second = batch.engine.requests
    assert first.seed != second.seed, "equal prompts in one call must not share their draws"
    assert first.sampling == SamplingParams(0.5) and first.stop_ids == (END,)
    again = llm(encode("a"))
    again.generate("x", seed=3)
    assert again.engine.requests[0].seed == first.seed
    assert llm(encode("a"), encode("b")).generate("x", n=2) == ["a", "b"]

    room = llm(encode("a"))
    room.generate("x" * 10, max_new_tokens=None)
    assert room.engine.requests[0].max_new_tokens == 54
    assert "max_len" in raises(ValueError, llm().generate, "x" * 64)
    assert "empty" in raises(ValueError, llm().generate, "")
    assert "no chat template" in raises(ValueError, llm().chat, [{"role": "user", "content": "x"}])

    template = ("{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
                "{% if think %}!{% endif %}")
    chat = TemplateChat(TOK, template, {"bos_token": "<|endoftext|>"})
    talk = llm(encode("yes"), encode("no"), encode("ok"), chat=chat)
    turn = [{"role": "user", "content": "hi"}]
    assert talk.chat(turn) == "yes"
    assert talk.chat([turn], template_options={"think": True}) == ["no"]
    ids = [r.prompt_ids for r in talk.engine.requests]
    bos = TOK.token_to_id("<|endoftext|>")
    assert ids == [[bos, *encode("[user]hi")], [bos, *encode("[user]hi!")]]
    raises(InvalidConversation, talk.chat, [{"role": "user", "content": "<|im_end|>"}])
    print("ok  text: split characters, stop strings, n, seeds, room, chat rendering")


def make_repo(name: str, path: str):
    torch.manual_seed(0)
    model = build_model(name, CONFIGS[name])
    model.init_weights(std=0.08)
    config = {"model": {"name": name, "config": CONFIGS[name]},
              "data": {"eos_token": "<|endoftext|>", "pad_token": "<|fim_pad|>", "seq_len": 128}}
    export_hf(model.eval(), config, TOK, path)
    return model


def expected(model, prompt: str, new: int, stop_ids=()) -> str:
    """greedy, by the full forward at every step."""
    [tokens] = generate_ids(model, [TOK.encode(prompt).ids], new, stop_ids=stop_ids)
    if tokens[-1] in stop_ids:
        tokens = tokens[:-1]
    head = TOK.decode(encode(prompt))
    return TOK.decode(encode(prompt) + tokens)[len(head):].rstrip("\ufffd")


def test_load():
    for name in CONFIGS:
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "repo")
            model = make_repo(name, path)
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown):
                llm = load(path, max_slots=4, max_len=64)
            assert "4 slots x 64" in shown.getvalue(), shown.getvalue()
            stops = {TOK.token_to_id("<|endoftext|>"), END}
            assert set(llm.stop_ids) == stops and llm.sampling == SamplingParams()
            prompts = ["hello", "a much longer prompt", "é"]
            got = llm.generate(prompts, max_new_tokens=20, temperature=0)
            assert got == [expected(model, p, 20, stops) for p in prompts], (name, got)
            text = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
            assert (llm.chat([{"role": "user", "content": "hi"}], max_new_tokens=9, temperature=0)
                    == expected(model, text, 9, stops))

            # what the repo says about sampling and stopping
            file = Path(path) / "generation_config.json"
            file.write_text(json.dumps({"do_sample": True, "temperature": 0.6, "top_k": 20,
                                        "top_p": 0.95, "eos_token_id": [END]}))
            with contextlib.redirect_stdout(shown := io.StringIO()):
                llm = load(path, max_slots=2, quiet=True)
            assert not shown.getvalue(), "quiet printed something"
            assert llm.sampling == SamplingParams(0.6, 20, 0.95)
            assert llm.engine.max_len == 128, "max_len should be the model's context"
            assert (llm.generate("abc", max_new_tokens=12, seed=1)
                    == llm.generate("abc", max_new_tokens=12, seed=1))
        print(f"ok  load {name}: greedy text equals the uncached forward, repo defaults")


def test_refuses():
    with tempfile.TemporaryDirectory() as root:
        # only a config.json: anything that looked for weights would fail otherwise
        config = Path(root) / "config.json"
        config.write_text(json.dumps({"model_type": "mamba2"}))
        message = raises(UnsupportedModel, load, root)
        assert "mamba2" in message and "llama, qwen3" in message, message
        config.write_text(json.dumps({"model_type": "llama", "hidden_act": "gelu"}))
        assert "gelu" in raises(UnsupportedModel, load, root)
    assert "hub name" in raises(ValueError, load, "no-such-model")
    print("ok  refuse: unsupported families and variants, from config.json alone")


def test_checkpoint_and_cli():
    with tempfile.TemporaryDirectory() as root:
        torch.manual_seed(1)
        model = build_model("qwen3_dense", CONFIGS["qwen3_dense"])
        model.init_weights(std=0.08)
        tokenizer = str(Path(root) / "tokenizer.json")
        TOK.save(tokenizer)
        config = {
            "run_name": "tiny", "model": {"name": "qwen3_dense", "config": CONFIGS["qwen3_dense"]},
            "data": {"tokenizer": tokenizer, "seq_len": 64, "eos_token": "<|endoftext|>",
                     "pad_token": "<|fim_pad|>", "source": {"messages_field": "messages"}},
            "checkpointing": {"dir": root},
        }
        with contextlib.closing(Checkpointer(checkpoint_dir(config))) as checkpointer:
            checkpointer.begin(7)
            checkpointer.save_model(model, 7)
            checkpointer.commit(7)
        llm = load_checkpoint(config, 7, max_slots=2, quiet=True)
        assert llm.generate("abc", max_new_tokens=10, temperature=0) == expected(
            model.eval(), "abc", 10, llm.stop_ids)
        assert isinstance(llm.chat([{"role": "user", "content": "hi"}], max_new_tokens=3), str)
        print("ok  train: a torchure checkpoint")

        repo = str(Path(root) / "repo")
        make_repo("llama3", repo)
        prompts, out = Path(root) / "in.jsonl", Path(root) / "out.jsonl"
        prompts.write_text('plain\n"a\\nb"\n{"prompt": "p"}\n'
                           '{"messages": [{"role": "user", "content": "hi"}]}\n')
        with contextlib.redirect_stdout(io.StringIO()):
            cli(["generate", "--model", repo, "--prompts", str(prompts), "--out", str(out),
                 "--n", "2", "--max-new-tokens", "4", "--max-slots", "3", "--max-len", "128"])
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert [r["prompt"] for r in rows[:3]] == ["plain", "a\nb", "p"], rows
        assert rows[3]["prompt"][0]["content"] == "hi"
        assert all(len(r["completions"]) == 2 for r in rows)
        print("ok  cli: text and conversations from one file")

        shown, stdin = io.StringIO(), sys.stdin
        sys.stdin = io.StringIO("hi\n<|im_end|>\n/reset\nyo\n")
        try:
            with contextlib.redirect_stdout(shown):
                cli(["chat", "--model", repo, "--max-new-tokens", "4", "--max-slots", "1",
                     "--max-len", "128", "--device", "cpu"])
        finally:
            sys.stdin = stdin
        assert shown.getvalue().count("[ttft ") == 2, shown.getvalue()
        assert "control token" in shown.getvalue(), shown.getvalue()
        print("ok  cli: chat")


def test_repo(repo: str):
    llm = load(repo, max_slots=2, max_len=512)
    text = llm.generate("The capital of France is", max_new_tokens=8, temperature=0)
    print(repr(text))
    assert "Paris" in text
    answer = llm.chat([{"role": "user", "content": "What is 2 + 2? Answer with one number."}],
                      max_new_tokens=16, temperature=0, template_options={"enable_thinking": False})
    print(repr(answer))
    assert "4" in answer
    print(f"ok  {repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=None)
    args = parser.parse_args()
    assert ummm.load is load, "ummm.load must be the function, not the module"
    test_text()
    test_refuses()
    test_load()
    test_checkpoint_and_cli()
    if args.repo:
        test_repo(args.repo)
    print("all load tests passed")
