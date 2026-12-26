"""
the engine against torchure's reference decoding, on tiny cpu models in fp32:
the same tokens and logprobs whatever the slot count, order or neighbours.

run: python tests/engine.py [test names]
"""

import contextlib
import functools

import torch
from common import DENSE, MODELS, VOCAB, build, prompts, raises, reference, run_all

import ummm.engine as module
from torchure.models.builder import build_model
from ummm import Engine, Request, SamplingParams

GREEDY = SamplingParams(temperature=0)


def engine(model, **kwargs):
    return Engine(model, **{"max_slots": 4, "max_len": 64, "verbose": False, **kwargs})


def same(model, requests, rollouts, stop_ids=(), tol=1e-4):
    assert [(r.request, r.sample) for r in rollouts] == [
        (i, k) for i, request in enumerate(requests) for k in range(request.n)]
    for r in rollouts:
        request = requests[r.request]
        tokens, logprobs = reference(model, request, r.sample, stop_ids)
        assert r.tokens == tokens, (r.request, r.sample, r.tokens, tokens)
        gap = max(abs(a - b) for a, b in zip(r.logprobs, logprobs, strict=True))
        assert gap < tol, f"logprobs differ by {gap:.1e}"
        stops = stop_ids if request.stop_ids is None else request.stop_ids
        assert r.finish_reason == ("stop" if tokens[-1] in stops else "length")
        assert r.prompt_ids == list(request.prompt_ids)


def mixed_requests(seed=1):
    """long and short, greedy, sampled and filtered, one and many samples."""
    lengths = (1, 40, 7, 23, 3, 17, 30, 12)
    kinds = (GREEDY, SamplingParams(), SamplingParams(0.7), SamplingParams(1.0, top_k=5),
             SamplingParams(1.0, top_p=0.6), SamplingParams(1.3, top_k=20, top_p=0.9))
    return [Request(p, n=1 + i % 3, max_new_tokens=(4, 24, 11, 1)[i % 4],
                    sampling=kinds[i % len(kinds)], seed=i)
            for i, p in enumerate(prompts(lengths, seed))]


def check_reference(name: str):
    """more requests than slots, so slots are reused by shorter and longer ones."""
    model, requests = build(name), mixed_requests()
    for slots in (1, 3, 16):
        same(model, requests, engine(model, max_slots=slots).generate(requests))


for _name in MODELS:
    globals()[f"test_reference_{_name}"] = functools.partial(check_reference, _name)


def test_order_and_neighbours():
    model, requests = build("qwen3"), mixed_requests()
    e = engine(model, max_slots=5)
    want = {(r.request, r.sample): r.tokens for r in e.generate(requests)}
    order = [5, 0, 7, 2, 6, 1, 4, 3]
    for r in e.generate([requests[i] for i in order]):
        assert r.tokens == want[order[r.request], r.sample]
    for i, request in enumerate(requests):
        assert [r.tokens for r in e.generate([request])] == [want[i, k] for k in range(request.n)]


def test_slot_reuse():
    """long rollouts, then short ones in the same slots, for state that isn't hidden by a length."""
    for name in ("qwen3", "kimi", "inkling2"):
        model = build(name)
        e = engine(model, max_slots=2)
        for lengths, new in (((40, 38), 24), ((1, 2, 3), 5), ((30,), 8)):
            requests = [Request(p, max_new_tokens=new, seed=3) for p in prompts(lengths)]
            same(model, requests, e.generate(requests))


def test_bucket_edges():
    model = build("qwen3")
    e = engine(model, max_slots=6, max_len=140)
    requests = [Request(p, max_new_tokens=4, sampling=GREEDY)
                for p in prompts((1, 63, 64, 65, 127, 128, 129, 136))]
    same(model, requests, e.generate(requests))     # the last ends exactly at max_len


def test_more_samples_than_slots():
    for name in ("qwen3", "kimi", "inkling2"):
        model = build(name)
        e = engine(model, max_slots=3)
        requests = [Request(p, n=n, max_new_tokens=9, seed=n)
                    for p, n in zip(prompts((11, 5, 20)), (8, 2, 5), strict=True)]
        got = e.generate(requests)
        same(model, requests, got)
        assert e.stats["prefill_tokens"] == 36, "a prompt is computed once"
        assert len({tuple(r.tokens) for r in got[:8]}) == 8, "samples must differ"


def test_lengths_per_sample():
    """samples of one prompt with their own limits, over several admissions."""
    model = build("kimi")
    e = engine(model, max_slots=3)
    requests = [Request(p, n=5, max_new_tokens=(9, 1, 20, 4, 13), seed=i)
                for i, p in enumerate(prompts((11, 30)))]
    got = e.generate(requests)
    same(model, requests, got)
    assert [len(r.tokens) for r in got] == [9, 1, 20, 4, 13] * 2
    assert e.stats["prefill_tokens"] == 41
    raises(ValueError, lambda: e.generate([Request([1], n=3, max_new_tokens=(1, 2))]), "n=3")


def test_stops():
    model = build("qwen3")
    prompt = prompts((9,))[0]
    free = engine(model).generate([Request(prompt, max_new_tokens=20, sampling=GREEDY)])[0].tokens
    first = {t: i for i, t in reversed(list(enumerate(free)))}
    e = engine(model, stop_ids=(free[0],))
    assert e.generate([Request(prompt, max_new_tokens=20, sampling=GREEDY)])[0].tokens == free[:1]
    late = max(first, key=first.get)
    requests = [Request(prompt, max_new_tokens=20, sampling=GREEDY, stop_ids=s)
                for s in (None, (), (late,), (late, free[0]))]
    got = e.generate(requests)
    assert [len(r.tokens) for r in got] == [1, 20, first[late] + 1, 1]
    assert [r.finish_reason for r in got] == ["stop", "length", "stop", "stop"]
    # a stop token on the last allowed token is still a stop
    r = e.generate([Request(prompt, max_new_tokens=first[late] + 1, sampling=GREEDY, stop_ids=(late,))])
    assert r[0].finish_reason == "stop"


@contextlib.contextmanager
def late(lag: int):
    """the cpu always `lag` looks behind, as a slow gpu would leave it."""
    class Late(module._HostCopy):
        def ready(self):
            return False

    real = module._HostCopy, module.CPU_IN_FLIGHT
    module._HostCopy, module.CPU_IN_FLIGHT = Late, lag
    try:
        yield
    finally:
        module._HostCopy, module.CPU_IN_FLIGHT = real


def check_compaction(name: str):
    """a few long rollouts outlive the rest and move into a smaller batch."""
    model = build(name)
    requests = [Request(p, max_new_tokens=40 if i in (6, 13, 15) else 2 + i % 3, seed=i)
                for i, p in enumerate(prompts(range(3, 19)))]
    for lag in (0, 1, 4):
        e = engine(model, max_slots=16)
        sizes, moves = [], []
        step, move = e.runner.step, e.runner.move
        e.runner.step = lambda n, *a, _f=step, _s=sizes: (_s.append(n), _f(n, *a))
        e.runner.move = lambda s, d, x, _f=move, _m=moves: (_m.append(len(s)), _f(s, d, x))
        with late(lag):
            same(model, requests, e.generate(requests))
        assert moves and sizes[0] == 16 and sizes[-1] <= 4, (moves, sizes)


def test_compaction_kv():
    check_compaction("olmo3")


def test_compaction_kimi():
    check_compaction("kimi")


def test_compaction_inkling2():
    check_compaction("inkling2")


def test_late_reading():
    """the cpu running steps ahead of what it has read changes nothing."""
    model, requests = build("kimi"), mixed_requests()
    want = [r.tokens for r in engine(model, max_slots=3).generate(requests)]
    for lag in (1, 2, 5):
        with late(lag):
            assert [r.tokens for r in engine(model, max_slots=3).generate(requests)] == want, lag


def test_stream_and_abandon():
    model, requests = build("qwen3"), mixed_requests()
    e = engine(model)
    want = e.generate(requests)
    got = sorted(e.stream(requests), key=lambda r: (r.request, r.sample))
    assert got == want
    stream = e.stream(requests)
    next(stream)
    raises(RuntimeError, lambda: e.refresh_weights(model), "running")
    raises(RuntimeError, lambda: e.generate(requests), "running")
    stream.close()
    assert e.generate(requests) == want, "an abandoned stream left something behind"
    assert e.generate([]) == []


def test_refuses():
    model = build("qwen3")
    e = engine(model, max_len=32)
    ok = prompts((8,))[0]
    raises(ValueError, lambda: e.generate([Request(ok), Request(ok, max_new_tokens=25)]), "request 0")
    raises(ValueError, lambda: e.generate([Request(ok, max_new_tokens=25)]), "33", "max_len=32")
    raises(ValueError, lambda: e.generate([Request([], max_new_tokens=2)]), "empty")
    raises(ValueError, lambda: e.generate([Request([VOCAB], max_new_tokens=2)]), "vocabulary")
    raises(ValueError, lambda: e.generate([Request(ok, n=0, max_new_tokens=2)]))
    raises(ValueError, lambda: SamplingParams(top_p=0))
    raises(ValueError, lambda: SamplingParams(temperature=-1))
    raises(ValueError, lambda: engine(model, stop_ids=range(9)), "at most 8")
    raises(ValueError, lambda: engine(model, attention="flex"), "compile")
    torch.manual_seed(0)
    encoder = build_model("qwen3_dense", {**DENSE, "head_dim": 16, "causal": False})
    raises(NotImplementedError, lambda: engine(encoder))


def test_weights():
    """the copy is private, follows a refresh, and keeps tied weights tied."""
    model, other = build("qwen3"), build("qwen3", seed=5)
    request = [Request(prompts((9,))[0], max_new_tokens=8, sampling=GREEDY)]
    e = engine(model)
    head = e.model.lm_head.weight
    assert head is e.model.token_emb.weight and head is not model.lm_head.weight
    before = e.generate(request)
    address = head.data_ptr()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    assert e.generate(request) == before, "the engine must not see the live weights"
    for source in (other, other.state_dict(), other.named_parameters()):
        e.refresh_weights(source)
        same(other, request, e.generate(request))
    assert e.weight_version == 3 and e.generate(request)[0].weight_version == 3
    assert head.data_ptr() == address and e.model.lm_head.weight is e.model.token_emb.weight
    partial = dict(list(other.named_parameters())[:-1])
    raises(ValueError, lambda: e.refresh_weights(partial), "no weights for")
    raises(ValueError, lambda: e.refresh_weights({"nope": torch.zeros(1)}), "nope")

    # a trainer's module: hooks, a patched forward, training mode, moved router biases
    moe = build("kimi").train()
    moe.blocks[1].forward = torch.compile(moe.blocks[1].forward, backend="eager")
    moe.blocks[0].register_forward_pre_hook(lambda *a: 1 / 0)
    e = engine(moe)
    assert not e.model.training and moe.training
    e.generate(request)
    with torch.no_grad():
        moe.blocks[2].ffn.router_bias.add_(torch.randn(6))
    e.refresh_weights(moe)
    assert torch.equal(e.model.blocks[2].ffn.router_bias, moe.blocks[2].ffn.router_bias)
    moe.blocks[0]._forward_pre_hooks.clear()
    same(moe.eval(), request, e.generate(request))


def check_compiled(name: str, attention: str):
    """compiled blocks give the same tokens, and nothing compiles once warm."""
    from torch._dynamo.utils import counters

    model, requests = build(name), mixed_requests()
    e = engine(model, max_slots=6, max_len=300, compile=True, attention=attention)
    long = [Request(p, max_new_tokens=6, seed=9) for p in prompts((127, 128, 129, 260))]
    e.warmup()
    same(model, requests, e.generate(requests), tol=2e-4)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs > 0
    same(model, long, e.generate(long), tol=2e-4)
    same(model, requests[::-1], e.generate(requests[::-1]), tol=2e-4)
    assert counters["stats"]["unique_graphs"] == graphs, "recompiled after warmup"


def check_sleep(name: str):
    """the cache's memory goes and comes back; the weights can change in between."""
    model, other, requests = build(name), build(name, seed=5), mixed_requests()
    e = engine(model)
    same(model, requests, e.generate(requests))
    held = [s.nbytes() for s in e.runner._storages()]
    assert all(held)
    e.sleep()
    e.sleep()
    assert not any(s.nbytes() for s in e.runner._storages())
    e.refresh_weights(other)
    e.wake()
    assert [s.nbytes() for s in e.runner._storages()] == held
    same(other, requests, e.generate(requests))
    e.sleep()
    same(other, requests, e.generate(requests))     # wakes by itself
    e.sleep()
    assert len(e.prefill(requests[:2])) == 2
    e.submit(requests[0])
    raises(RuntimeError, e.sleep, "running")

    e = engine(model)
    e.sleep()
    e.sleep(weights=True)
    assert not any(p.untyped_storage().nbytes() for p in e.model.parameters())
    raises(RuntimeError, lambda: e.generate(requests), "refresh_weights")
    raises(RuntimeError, e.wake, "refresh_weights")
    raises(ValueError, lambda: e.refresh_weights({}), "no weights")
    assert not any(p.untyped_storage().nbytes() for p in e.model.parameters()), "failed refresh leaked storages"
    raises(RuntimeError, e.wake, "refresh_weights")     # a failed refresh is none
    e.refresh_weights(other)
    same(other, requests, e.generate(requests))
    for borrowed in (engine(model, share=True), engine(model, copy=False)):
        raises(ValueError, lambda b=borrowed: b.sleep(weights=True), "own copy")
        borrowed.sleep()
        same(model, requests, borrowed.generate(requests))


for _name in MODELS:
    globals()[f"test_sleep_{_name}"] = functools.partial(check_sleep, _name)


def test_live_refresh():
    """new weights while requests run: the same ones change nothing, others do from then on."""
    def run(new):
        e = Engine(build("qwen3"), max_slots=4, max_len=64, dtype=torch.float32, verbose=False)
        e.submit(Request([1, 2, 3], n=2, max_new_tokens=24, seed=5))
        out = []
        for _ in range(8):
            out += e.step()
        assert e.busy and not out
        if new is not None:
            raises(RuntimeError, lambda: e.refresh_weights(new), "running")
            e.refresh_weights(new, live=True)
        while e.busy:
            out += e.step()
        assert all(r.weight_version == (new is not None) for r in out)
        return [r.tokens for r in sorted(out, key=lambda r: r.sample)]

    other = build("qwen3")
    with torch.no_grad():
        for p in other.parameters():
            p.mul_(-1.5)
    want = run(None)
    assert run(build("qwen3")) == want
    changed = run(other)
    assert changed != want and all(a[:4] == b[:4] for a, b in zip(changed, want, strict=True))


def test_sleep_compiled():
    from torch._dynamo.utils import counters

    model, requests = build("qwen3"), mixed_requests()
    e = engine(model, compile=True)
    same(model, requests, e.generate(requests), tol=2e-4)
    graphs = counters["stats"]["unique_graphs"]
    e.sleep()
    same(model, requests, e.generate(requests), tol=2e-4)
    assert counters["stats"]["unique_graphs"] == graphs, "recompiled after sleep"


def test_prefill_batches():
    """prompts share a prefill unless that is mostly padding; the least width is free."""
    e = engine(build("qwen3"), max_slots=16, max_len=1024)

    def batches(*lengths):
        return [(sorted(b), width) for b, width in e._batches(list(lengths), lambda n: n)]

    assert batches(1, 5, 18, 30, 64) == [([1, 5, 18, 30, 64], 64)]
    assert batches(20, 1000, 500, 600) == [([600, 1000], 1024), ([500], 512), ([20], 64)]
    assert [len(b) for b, _ in batches(*[8] * 40)] == [16, 16, 8]
    e._fixed_prefill = True     # powers of 2 from 128
    assert batches(3, 40, 100) == [([3, 40, 100], 128)]
    assert batches(3, 300, 200) == [([300], 512), ([200], 256), ([3], 128)]


def test_reserve():
    """memory kept free: as ever on large gpus, on small ones by how much prefill can hold."""
    G = module.GIB
    assert module._reserve(94 * G, 4096) == 94 * G // 20
    assert module._reserve(24 * G, 4096) == 2 * G
    assert module._reserve(8 * G, 4096) == 1.25 * G
    assert module._reserve(8 * G, module.PREFILL_TOKENS) == 2 * G
    # "auto" where nothing fits beside 2 GiB: 8b in 4 bits on 8 GB
    assert module._few_slots(int(2.1 * G), 8 * G, int(0.57 * G), 4096) == 1
    assert module._few_slots(int(1.7 * G), 8 * G, int(0.57 * G), 4096) == 0
    assert module._few_slots(int(2.1 * G), 94 * G, int(0.57 * G), 4096) == 0


for _name in ("qwen3", "olmo3", "looped", "inkling2", "kimi"):
    for _attention in ("sdpa", "flex"):
        globals()[f"test_compiled_{_name}_{_attention}"] = functools.partial(
            check_compiled, _name, _attention)


if __name__ == "__main__":
    run_all(globals())
