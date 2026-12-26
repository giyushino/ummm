"""
    ummm generate --model Qwen/Qwen3-0.6B "The capital of France is"
    ummm generate --model Qwen/Qwen3-0.6B --prompts prompts.jsonl --out out.jsonl
    ummm chat --model Qwen/Qwen3-0.6B
    ummm serve --model Qwen/Qwen3-0.6B      # an openai api on localhost:8000

--config run.json --step N instead of --model samples a torchure checkpoint.
"""

import argparse
import json
import os


def read_prompts(path: str) -> list:
    """
    one per line: a json string, {"prompt": text}, a conversation (a list of
    messages, or {"messages": [...]}), or else the line itself as text.
    """
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                value = line
            if isinstance(value, dict):
                value = value.get("messages", value.get("prompt"))
                if value is None:
                    raise ValueError(f"{path}: a line has neither 'prompt' nor 'messages': {line[:80]}")
            prompts.append(value if isinstance(value, (str, list)) else line)
    return prompts


def _load(args):
    from ummm.load import load, load_checkpoint

    if bool(args.model) == bool(args.config) or (args.config and args.step is None):
        raise SystemExit("name one model: --model NAME, or --config FILE --step N")
    options = {"max_slots": args.max_slots, "max_len": args.max_len, "device": args.device,
               "compile": args.compile, "quantize": args.quantize,
               "speculate": args.speculate}
    if getattr(args, "prefix_cache", False):
        options |= {"paged": True, "prefix_cache": True}
    if args.model:
        return load(args.model, **options)
    return load_checkpoint(args.config, args.step, **options)


def _sampling(args) -> dict:
    return {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
            "top_k": args.top_k, "top_p": args.top_p, "stop": args.stop, "seed": args.seed}


def generate(args) -> None:
    prompts = [args.prompt] if args.prompt is not None else []
    if args.prompts:
        prompts += read_prompts(args.prompts)
    if not prompts:
        raise SystemExit("nothing to generate: give a prompt or --prompts FILE")
    llm = _load(args)
    done: list = [None] * len(prompts)
    # text and conversations can be mixed in one file: one engine call for each
    for kind, run in ((str, llm.generate), (list, llm.chat)):
        at = [i for i, p in enumerate(prompts) if isinstance(p, kind)]
        if at:
            for i, out in zip(at, run([prompts[i] for i in at], n=args.n, **_sampling(args)),
                              strict=True):
                done[i] = [out] if args.n == 1 else out
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for prompt, outs in zip(prompts, done, strict=True):
                f.write(json.dumps({"prompt": prompt, "completions": outs}, ensure_ascii=False) + "\n")
        return
    for outs in done:
        for out in outs:
            print(f"{out}\n")


def _speed(stats) -> str:
    if stats.ttft is None:
        return "[no tokens]"
    tps = "" if stats.tps is None else f", {stats.tps:.1f} tok/s"
    return f"[ttft {stats.ttft * 1000:.0f} ms{tps}, {stats.tokens} tokens]"


def _load_compiled(args):
    """compiled before the first request on a gpu, unless --eager."""
    import torch

    if args.compile and args.eager:
        raise SystemExit("pass --compile or --eager, not both")
    cuda = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu")).type == "cuda"
    args.compile = args.compile or (cuda and not args.eager)
    llm = _load(args)
    if args.compile:
        print("compiling the decode step ...", flush=True)
        print(f"compiled in {llm.engine.warmup():.0f} s")
    return llm


def chat(args) -> None:
    llm = _load_compiled(args)
    print("type a message; /reset starts over, ctrl-c stops an answer, ctrl-d quits")
    system = [{"role": "system", "content": args.system}] if args.system else []
    history = list(system)
    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/reset":
            history = list(system)
        elif text:
            history.append({"role": "user", "content": text})
            answer = ""
            try:
                for piece in llm.chat_stream(history, **_sampling(args)):
                    answer += piece
                    print(piece, end="", flush=True)
            except KeyboardInterrupt:   # enough: what was said stays in the conversation
                pass
            except ValueError as exc:   # too long, a control token: the session goes on
                history.pop()
                print(exc)
                continue
            history.append({"role": "assistant", "content": answer})
            print(f"\n{_speed(llm.stream_stats)}")


def serve(args) -> None:
    from ummm.server import serve as run

    llm = _load_compiled(args)
    run(llm, args.host, args.port, api_key=args.api_key)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ummm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", help="a hub name (org/name[@revision]) or a local directory")
    common.add_argument("--config", help="a torchure run's config, with --step")
    common.add_argument("--step", type=int)
    common.add_argument("--max-new-tokens", type=int, default=None,
                        help="default: whatever max-len leaves room for")
    common.add_argument("--temperature", type=float, default=None,
                        help="0 is greedy; default: the model repo's")
    common.add_argument("--top-k", type=int, default=None)
    common.add_argument("--top-p", type=float, default=None)
    common.add_argument("--stop", action="append", default=[], metavar="TEXT", help="repeatable")
    common.add_argument("--seed", type=int, default=None)
    common.add_argument("--max-slots", default="auto",
                        type=lambda s: s if s == "auto" else int(s),
                        help="sequences decoded at once; default: what fits")
    common.add_argument("--max-len", type=int, default=None, help="prompt + completion, in tokens")
    common.add_argument("--device", default=None)
    common.add_argument("--compile", action="store_true",
                        help="slower to start, faster to run: for many prompts")
    common.add_argument("--quantize", choices=("int4",), help="4-bit weights, for a small gpu")
    common.add_argument("--speculate", type=int, default=None, metavar="K",
                        help="guess K tokens ahead (try 8) where the answer repeats the prompt, "
                             "as in editing code: for one or a few users")
    eager = argparse.ArgumentParser(add_help=False)
    eager.add_argument("--eager", action="store_true",
                       help="don't compile: starts at once, runs slower")
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("generate", parents=[common], help="complete prompts")
    sub.add_argument("prompt", nargs="?")
    sub.add_argument("--prompts", metavar="FILE", help=read_prompts.__doc__)
    sub.add_argument("--out", metavar="FILE", help="write {prompt, completions} json lines here")
    sub.add_argument("--n", type=int, default=1, help="samples per prompt")
    sub.set_defaults(run=generate)
    sub = commands.add_parser("chat", parents=[common, eager], help="talk to a model")
    sub.add_argument("--system", default=None)
    sub.set_defaults(run=chat)
    sub = commands.add_parser("serve", parents=[common, eager], help="an openai-compatible http server")
    sub.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to be reachable from outside")
    sub.add_argument("--port", type=int, default=8000)
    sub.add_argument("--api-key", default=os.environ.get("UMMM_API_KEY"),
                     help="ask clients for this key; default: $UMMM_API_KEY")
    sub.add_argument("--prefix-cache", action="store_true",
                     help="don't compute again what a prompt shares with earlier ones: for chats and "
                          "long system prompts")
    sub.set_defaults(run=serve)
    args = parser.parse_args(argv)
    args.run(args)
