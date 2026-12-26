"""
requests that come and go, and prompts computed by another engine: the same
tokens as torchure's reference decoding, on tiny cpu models in fp32.

run: python tests/serve.py [test names]
"""

import functools
import pickle
import random
from dataclasses import replace

from common import MODELS, build, raises, reference, run_all
from engine import engine, late, mixed_requests, same

from ummm import Disaggregated, Request
from ummm.attention import BLOCK
from ummm.pages import Pages
from ummm.scheduler import Job, Parked, Scheduler


def drain(e, ids: dict[int, int], between=lambda turn: None):
    """step until idle; rollouts with our index, in order."""
    out, turn = [], 0
    while e.busy:
        out += e.step()
        between(turn)
        turn += 1
    return sorted((replace(r, request=ids[r.request]) for r in out),
                  key=lambda r: (r.request, r.sample))


def check_live(name: str):
    """requests submitted a few steps apart, into slots others are using."""
    model, requests = build(name), mixed_requests()
    for lag in (0, 2):
        for slots in (2, 5):
            e = engine(model, max_slots=slots)
            ids = {e.submit(requests[0]): 0}

            def more(turn, e=e, ids=ids):
                if turn % 3 == 0 and len(ids) < len(requests):
                    ids[e.submit(requests[len(ids)])] = len(ids)

            with late(lag):
                got = drain(e, ids, more)
            assert len(ids) == len(requests)
            same(model, requests, got)


for _name in ("qwen3", "olmo3", "kimi", "inkling2"):
    globals()[f"test_live_{_name}"] = functools.partial(check_live, _name)


def test_live_and_generate():
    model, requests = build("qwen3"), mixed_requests()
    e = engine(model)
    assert e.step() == [] and not e.busy
    first = e.submit(requests[0])
    raises(RuntimeError, lambda: e.generate(requests), "running")
    raises(RuntimeError, lambda: e.refresh_weights(model), "running")
    raises(ValueError, lambda: e.submit(Request([], max_new_tokens=2)), "empty")
    same(model, requests[:1], drain(e, {first: 0}))
    same(model, requests, e.generate(requests))
    second = e.submit(requests[1])
    assert second == first + 1, "ids are not reused"
    drain(e, {second: 1})
    stream = e.stream(requests)
    next(stream)
    raises(RuntimeError, lambda: e.submit(requests[0]), "running")
    raises(RuntimeError, e.step, "running")
    stream.close()
    same(model, requests, e.generate(requests))


def test_cancel():
    """at any moment, and whoever is left is not disturbed."""
    for name in ("qwen3", "kimi"):
        model, requests = build(name), mixed_requests()
        for lag in (0, 2):
            for at in (0, 1, 4, 9, 20):
                e = engine(model, max_slots=3)
                with late(lag):
                    ids = {e.submit(r): i for i, r in enumerate(requests)}
                    gone, seen = [1, 2, 7], []

                    def stop(turn, e=e, at=at, seen=seen, gone=gone):
                        if turn == at:
                            for i in gone:
                                e.cancel(i)     # (a new engine counts from 0)
                            seen.append(True)

                    got = drain(e, ids, stop)
                    assert seen
                    kept = [i for i in range(len(requests)) if i not in gone]
                    rest = [r for r in got if r.request in kept]
                    assert len(rest) == sum(requests[i].n for i in kept)
                    for r in rest:
                        assert r.tokens == reference(model, requests[r.request], r.sample)[0]
                    only = e.submit(requests[1])
                    e.cancel(only)
                    assert not e.busy
                    same(model, requests, e.generate(requests))


def check_handoff(name: str):
    """a prompt computed by one engine, sampled by another."""
    model, requests = build(name), mixed_requests()
    first = engine(model, max_slots=3, max_len=40)      # only prompts have to fit
    second = engine(model, max_slots=4)
    handoffs = first.prefill(requests)
    assert [h.request for h in handoffs] == requests
    # nothing in it depends on where it was made
    handoffs = pickle.loads(pickle.dumps(handoffs))
    ids = {second.submit(h): i for i, h in enumerate(handoffs)}
    same(model, requests, drain(second, ids))
    assert second.stats["prefill_tokens"] == 0


for _name in MODELS:
    globals()[f"test_handoff_{_name}"] = functools.partial(check_handoff, _name)


def test_handoff_refuses():
    model = build("qwen3")
    first, second = engine(model, max_len=16), engine(model, max_len=16)
    ok = Request([1, 2, 3], max_new_tokens=4)
    (h,) = first.prefill([ok])
    raises(ValueError, lambda: first.prefill([Request([1] * 17)]), "prompt (17)", "max_len=16")
    raises(ValueError, lambda: second.submit(first.prefill([Request([1] * 9, max_new_tokens=9)])[0]), "18")
    raises(ValueError, lambda: engine(build("llama3")).submit(engine(build("olmo3")).prefill([ok])[0]),
           "different model")
    second.refresh_weights(model)
    raises(ValueError, lambda: second.submit(h), "weights 0")
    first.submit(ok)
    raises(RuntimeError, lambda: first.prefill([ok]), "running")


def check_disaggregated(name: str):
    model, requests = build(name), mixed_requests()
    # more prompts than may wait, one or two of each kind of engine
    for prefill, decode, waiting in ((1, 1, None), (2, 2, 1)):
        with Disaggregated([engine(model, max_slots=2, max_len=40) for _ in range(prefill)],
                           [engine(model, max_slots=4) for _ in range(decode)], waiting) as d:
            same(model, requests, d.generate(requests))
            ids = {d.submit(r): i for i, r in enumerate(requests)}
            same(model, requests, drain(d, ids))
            stream = d.stream(requests)
            next(stream)
            raises(RuntimeError, lambda: d.submit(requests[0]), "running")
            raises(RuntimeError, lambda: d.refresh_weights(model), "running")
            stream.close()
            assert not d.busy
            other = build(name, seed=5)
            d.refresh_weights(iter(other.state_dict().items()))     # waits for what was dropped
            same(other, requests, d.generate(requests))
            ids = [d.submit(r) for r in requests]
            d.cancel(ids[0])
            d.cancel(ids[5])
            left = {i: k for k, i in enumerate(ids) if k not in (0, 5)}
            assert {r.request for r in drain(d, left)} == set(left.values())


for _name in ("qwen3", "kimi", "inkling2"):
    globals()[f"test_disaggregated_{_name}"] = functools.partial(check_disaggregated, _name)


def test_disaggregated_failure():
    """an engine that fails is reported to the caller, who would wait forever otherwise."""
    model = build("qwen3")
    first, second = engine(model), engine(model)
    raises(ValueError, lambda: Disaggregated([first], [first]), "twice")
    d = Disaggregated([first], [second])
    raises(ValueError, lambda: d.submit(Request([1], max_new_tokens=64)), "65")

    def broken(*_):
        raise MemoryError("no room")

    second.runner.step = broken
    d.submit(Request([1, 2], max_new_tokens=4))
    raises(RuntimeError, lambda: d.step(timeout=None), "failed")
    raises(RuntimeError, lambda: d.submit(Request([1, 2], max_new_tokens=4)), "failed")
    d.close()
    raises(RuntimeError, lambda: d.refresh_weights(model), "failed")
    # refresh_weights on a closed Disaggregated raises instead of hanging
    d2 = Disaggregated([engine(model)], [engine(model)])
    d2.close()
    raises(RuntimeError, lambda: d2.refresh_weights(model), "closed")


def test_scheduler_pages():
    """no gpu needed: random traffic never loses a page or gives it away twice, and always ends."""
    rng = random.Random(0)
    parked = cancelled = 0
    for pages in (12, 20, 60):
        s = Scheduler(8, (1, 2, 4, 8), 640, Pages(pages))
        index = turn = 0
        while s.busy or index < 200:
            turn += 1
            assert turn < 100_000, "never ends"
            if index < 200 and rng.random() < 0.05:
                limits = tuple(rng.randint(1, 300) for _ in range(rng.randint(1, 4)))
                s.jobs.append(Job(index, Request([0] * rng.randint(1, 340), n=len(limits),
                                                 max_new_tokens=limits)))
                index += 1
            if s.live and rng.random() < 0.005:
                gone = rng.choice([slot.job.index for slot in s.live.values()])
                cancelled += len(s.cancel(gone))
            if not s.busy:
                continue
            while s.unpark():
                pass
            if s.should_admit():
                for job, slots in s.place():
                    if job.saved is None:
                        job.saved = (s.pages.take(-(-job.tokens // BLOCK)), None)
                    s.share_prompt(job, job.saved[0], slots)
                    if not job.waiting:
                        s.release(job)
            else:
                for _, slot in s.grow()[0]:
                    s.parked.append(Parked(slot, s.steps - slot.since, [], []))
                    parked += 1
                s.compact()
                assert s.live, "nothing can run"
                s.steps += 1
            s.collect(s.looks, [
                i in s.live and s.steps - s.live[i].since < s.live[i].job.request.limits[s.live[i].sample] - 1
                for i in range(8)])
            s.looks += 1
            held = [p for slot in s.live.values() for p in slot.pages]
            held += [p for job in s.jobs if job.saved for p in job.saved[0]]
            assert sorted([*set(held), *s.pages.free]) == list(range(1, pages)), "lost, or free and in use"
            assert all(s.pages.holders[p] == held.count(p) for p in set(held))
        assert s.pages.used == 0
    assert parked and cancelled, (parked, cancelled)


if __name__ == "__main__":
    run_all(globals())
