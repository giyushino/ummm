"""tiny fp32 cpu models and the slow, obviously correct answer to compare with."""

import os
import socket
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import torchure
from torchure.models.builder import build_model
from torchure.models.decode_state import ReferenceState
from ummm.sampler import sample, stream_key, uniform

VOCAB = 97
DENSE = {"num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "vocab_size": VOCAB,
         "ffn_dim": 128}
KIMI = {"num_layers": 5, "emb_dim": 32, "num_heads": 2, "head_dim": 8, "qk_nope_dim": 8,
        "qk_rope_dim": 4, "v_head_dim": 8, "q_lora_rank": 16, "kv_lora_rank": 12,
        "vocab_size": VOCAB, "latent_dim": 16, "moe_dim": 16, "num_experts": 6,
        "experts_per_token": 2, "shared_dim": 16, "dense_dim": 48, "attn_res_block_size": 2}
INKLING = {"num_layers": 6, "emb_dim": 32, "num_heads": 4, "num_kv_heads": 2, "head_dim": 8,
           "vocab_size": VOCAB, "block_size": 2, "loop_start": 2, "loop_end": 4, "num_passes": 3,
           "gate_rank": 4, "sliding_window": 6, "rel_dim": 4, "rel_extent": 5, "num_experts": 6,
           "experts_per_token": 2, "expert_dim": 16, "log_scale_floor": 8}
MODELS = {
    "qwen3": ("qwen3_dense", {**DENSE, "head_dim": 16}),
    "llama3": ("llama3", {**DENSE, "tie_embeddings": False}),
    "olmo3": ("olmo3", {**DENSE, "num_layers": 4, "head_dim": 16, "sliding_window": 6}),
    "looped": ("looped_qwen3", {
        "prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1, "num_heads": 4,
        "num_kv_heads": 2, "emb_dim": 64, "head_dim": 16, "vocab_size": VOCAB, "ffn_dim": 128}),
    "kimi": ("kimi_k31", KIMI),
    "inkling2": ("inkling2_mini", INKLING),
}


def build(name: str, seed: int = 0, std: float = 0.08):
    kind, config = MODELS[name]
    torch.manual_seed(seed)
    model = build_model(kind, config)
    model.init_weights(std=std)
    return model.eval()


def prompts(lengths, seed: int = 1) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (n,), generator=g, device="cpu").tolist() for n in lengths]


@torch.no_grad()
def reference(model, request, index: int, stop_ids=()) -> tuple[list[int], list[float]]:
    """sample `index` of a request, alone, through torchure's reference state."""
    stops = stop_ids if request.stop_ids is None else request.stop_ids
    p = request.sampling
    state = ReferenceState(model.decode_plan(), 1, len(request.prompt_ids) + request.limits[index])
    logits = state.run(model, torch.tensor([list(request.prompt_ids)]))[:, -1]
    tokens, logprobs = [], []
    key = torch.tensor([stream_key(request.seed, index)])
    filters = (torch.tensor([p.top_k]), torch.tensor([p.top_p])) if p.is_filtered else ()
    while True:
        token, logprob = sample(
            logits, torch.tensor([p.temperature]), uniform(key, torch.tensor([len(tokens)])), *filters)
        tokens.append(int(token))
        logprobs.append(float(logprob))
        if tokens[-1] in stops or len(tokens) == request.limits[index]:
            return tokens, logprobs
        logits = state.run(model, token[:, None])[:, -1]


def _rank(rank: int, world_size: int, port: int, fn, cuda: bool) -> None:
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=120))
    fn(torch.device("cuda", rank) if cuda else torch.device("cpu"))
    dist.barrier()
    dist.destroy_process_group()


def on_ranks(fn, gpus: str | None = None) -> None:
    """fn(device) on 2 and 3 cpu ranks with gloo, or on `gpus` ("0,1") with nccl. refuses busy ones."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if gpus:
        sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))
        from machine import gpus as found
        busy = [g["index"] for g in found() if g["index"] in gpus.split(",") and g["memory_mib"] > 500]
        if busy:
            raise SystemExit(f"gpus {busy} are in use; not starting")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    for world_size in (len(gpus.split(",")),) if gpus else (2, 3):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(_rank, (world_size, port, fn, bool(gpus)), nprocs=world_size)


def raises(kind, fn, *words) -> None:
    try:
        fn()
    except kind as error:
        missing = [w for w in words if w not in str(error)]
        assert not missing, f"the message lacks {missing}: {error}"
    else:
        raise AssertionError(f"expected {kind.__name__}")


def run_all(namespace: dict) -> None:
    """run every test_* in order, or those named on the command line."""
    tests = {name: fn for name, fn in namespace.items() if name.startswith("test_")}
    if sys.argv[1:] == ["--list"]:
        print(*tests, sep="\n")
        return
    unknown = set(sys.argv[1:]) - set(tests)
    assert not unknown, f"no such tests: {sorted(unknown)}"
    torch.set_num_threads(4)
    print(f"torchure at {Path(next(iter(torchure.__path__))).resolve()}")
    for name in sys.argv[1:] or tests:
        tests[name]()
        print(f"ok  {name[5:]}")
