"""
a paged cache on the cpu, and prompts that begin like earlier ones: the reference
decoder's tokens, whatever was found in the cache.

run: python tests/prefix.py [test names]
"""

import random

import torch
from common import VOCAB, build, prompts, raises, run_all
from engine import engine, late, mixed_requests, same

from ummm import Engine, Request, SamplingParams
from ummm.attention import BLOCK
from ummm.pages import Pages, page_keys
from ummm.slots import Decode, slot_bytes


def paged(model, pages=None, cache=True, **options):
    plan = Engine._plan_memory
    if pages is not None:
        Engine._plan_memory = lambda self, plan, slots, verbose: (slots, pages)
    try:
        return engine(model, **{"max_len": 640, "paged": True, "prefix_cache": cache, **options})
    finally:
        Engine._plan_memory = plan


def long_requests(seed=1):
    return [Request(p, n=1 + i % 3, max_new_tokens=(4, 150, 30)[i % 3], seed=i,
                    sampling=SamplingParams(1.0, top_k=(0, 5)[i % 2]))
            for i, p in enumerate(prompts((1, 300, 128, 129, 256, 40), seed))]


def growing_requests():
    """short prompts, long answers: four at once need 12 pages, and start with 4."""
    return [Request(p, max_new_tokens=230, seed=i)
            for i, p in enumerate(prompts((120, 100, 90, 125, 110, 60)))]


def test_paged():
    """without a prefix cache: also when rollouts have to wait for pages."""
    for name in ("qwen3", "olmo3"):
        model, requests = build(name), growing_requests()
        for pages in (None, 11):
            for lag in (0, 2):
                e = paged(model, pages, cache=False, expected_use=0.0)     # (starts too many)
                with late(lag):
                    same(model, requests, e.generate(requests))
                assert bool(e.stats["parked"]) == (pages == 11), e.stats
        same(model, long_requests(), paged(model, cache=False).generate(long_requests()))
        same(model, mixed_requests(), paged(model, cache=False).generate(mixed_requests()))


def test_turns():
    """a chat: each prompt is the last one, its answer and something new."""
    for name in ("qwen3", "llama3", "olmo3", "looped"):     # olmo3: with a window
        model = build(name)
        e, ids = paged(model), prompts((200,))[0]
        for turn in range(4):
            ask = [Request(ids, max_new_tokens=70, seed=turn)]
            (r,) = got = e.generate(ask)
            same(model, ask, got)
            # all full pages of what came before, which includes the last answer
            before = 0 if turn == 0 else (len(ids) - 11) // BLOCK * BLOCK
            assert e.stats["cached_tokens"] == before, (turn, e.stats["cached_tokens"], before)
            assert e.stats["prefill_tokens"] == len(ids) - before
            ids = [*ids, *r.tokens, *prompts((10,), seed=turn)[0]]


def test_mixed():
    """prefixes of several lengths in one batch, several samples, a prompt that is all cached."""
    for name in ("qwen3", "olmo3"):
        model, base = build(name), prompts((400,))[0]
        new = prompts((60,), seed=3)[0]
        requests = [Request([*base[:keep], *new[:more]], n=n, max_new_tokens=12, seed=i)
                    for i, (keep, more, n) in enumerate(
                        ((400, 0, 1), (384, 0, 3), (256, 60, 2), (130, 20, 5), (128, 1, 1), (100, 50, 2)))]
        for slots in (3, 16):
            e = paged(model, max_slots=slots)
            e.generate([Request(base, max_new_tokens=2)])
            same(model, requests, e.generate(requests))
            assert e.stats["cached_tokens"] >= 256 + 256 + 256 + 128 + 128, e.stats
            same(model, requests, e.generate(requests))


def test_little_memory():
    """remembered pages are given up when running requests need them."""
    model, requests = build("qwen3"), [Request(prompts((300,))[0], max_new_tokens=4), *growing_requests()]
    for pages in (11, 12):
        for lag in (0, 2):
            e, parked, cached = paged(model, pages, expected_use=0.0), 0, 0
            with late(lag):
                for _ in range(2):
                    e.generate(requests[:1])        # (what the last round left is gone by now)
                    same(model, requests, e.generate(requests))
                    parked, cached = parked + e.stats["parked"], cached + e.stats["cached_tokens"]
            assert parked and cached, (parked, cached)
            assert not any(e._pages.holders)
            assert e._pages.available == pages - 1


def test_emptied():
    model, other = build("qwen3"), build("qwen3", seed=5)
    ask = [Request(prompts((300,))[0], max_new_tokens=5)]
    e = paged(model)
    e.generate(ask)
    e.generate(ask)
    assert e.stats["cached_tokens"] == 256
    e.refresh_weights(other)
    same(other, ask, e.generate(ask))
    assert e.stats["cached_tokens"] == 0, "computed with the old weights"
    e.sleep()
    same(other, ask, e.generate(ask))
    assert e.stats["cached_tokens"] == 0, "the memory was given away"
    # a cancelled request leaves nothing wrong behind, and holds nothing
    e.submit(Request(prompts((500,), seed=9)[0], n=3, max_new_tokens=100))
    for _ in range(5):
        e.step()
    e.cancel(e._next - 1)
    assert not e.busy and not any(e._pages.holders)
    same(other, ask, e.generate(ask))
    # a live refresh while requests run must not let those old-weight pages into the cache
    with torch.no_grad():
        for p in other.parameters():
            p.mul_(2.0)
    e.submit(Request(ask[0].prompt_ids, max_new_tokens=6, sampling=SamplingParams(0)))
    e.step()
    e.step()
    e.refresh_weights(other, live=True)
    while e.busy:
        e.step()
    same(other, ask, e.generate(ask))
    assert e.stats["cached_tokens"] == 0, "pages from before a live refresh were cached"


def test_inactive_paged_mask_and_auto_plan():
    """an inactive sliding-window slot at a page boundary must still have a valid mask."""
    model = build("olmo3")
    e = paged(model, max_slots=4, max_len=256)
    state = Decode(e.runner.store, 2, flex=False)
    # row 0 is inactive with a stale length straddling page 0/1 (start > end on page 0)
    state.begin(torch.tensor([130, 10]), torch.tensor([False, True]), None)
    assert state.position_ids[0].item() == 0
    for mask in state.masks.values():
        at = torch.arange(BLOCK)
        assert mask.mask_mod(0, 0, 0, at).any(), "inactive row had an all-False mask"
    # _plan_pages with max_slots="auto" clamps slots instead of failing when smaller fits
    plan = model.decode_plan()
    page = slot_bytes(plan, BLOCK, e.dtype)
    vocab, beside = 151_936, 151_936 * 16 + 128 * 8
    e2 = paged(model, max_slots=4, max_len=128)
    slots, pages = e2._plan_pages(plan, "auto", 4 * page + 2 * beside, vocab, verbose=False)
    assert slots == 2 and pages >= 4, (slots, pages)


def test_refuses():
    raises(ValueError, lambda: engine(build("qwen3"), prefix_cache=True), "paged=True")
    raises(ValueError, lambda: engine(build("kimi"), paged=True), "only a kv cache")


def test_keys():
    a = [random.Random(0).randrange(VOCAB) for _ in range(600)]
    keys = page_keys(a, BLOCK)
    assert len(keys) == 4 and page_keys(a[:512], BLOCK) == keys and page_keys(a[:511], BLOCK) == keys[:3]
    b = [a[0] + 1, *a[1:]]
    assert not set(page_keys(b, BLOCK)) & set(keys), "a page's name covers all before it"


def test_pages():
    """random traffic: a name always leads to the page that was given it, untouched since."""
    rng, pages = random.Random(0), Pages(20)
    held, truth = [], {}
    for turn in range(20_000):
        if rng.random() < 0.5 and pages.available:
            keys = [bytes([rng.randrange(3), i]) for i in range(rng.randint(1, 5))]
            found = pages.find(keys)
            assert all(truth[p] == k for p, k in zip(found, keys, strict=False)), "not what it was named for"
            more = pages.take(min(len(keys) - len(found), pages.available))
            for p, k in zip(more, keys[len(found):], strict=False):
                truth[p] = k
            held.append((keys, found + more))
            if rng.random() < 0.5:
                pages.remember(keys, found + more)
        elif held:
            keys, mine = held.pop(rng.randrange(len(held)))
            taken = [pages.taken[p] for p in mine]
            pages.drop(mine)
            if rng.random() < 0.3 and pages.available:      # someone is faster
                for p in (other := pages.take(1)):
                    truth[p] = None
                held.append(([], other))
            pages.remember(keys, mine, taken)
        if turn % 5000 == 4999:
            pages.release()
            held.clear()
            assert pages.used == 0
        inside = [p for _, m in held for p in m]
        assert sorted([*set(inside), *pages.free, *pages.idle]) == list(range(1, 20))
        assert all(pages.holders[p] == inside.count(p) for p in range(20))
        assert set(pages.idle) <= set(pages.name) and not set(pages.free) & set(pages.name)
        assert {p: k for k, p in pages.named.items()} == pages.name


if __name__ == "__main__":
    run_all(globals())
