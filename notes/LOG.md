# Log

Newest first. What was decided and measured, and on what evidence.

## 2026-12-24: paged cache, dense throughput

One H100 NVL, torch 2.14.1+cu132, bf16, `--compile`, random weights, on 4d7e700.
Output tokens/s, medians of 1 to 3 repeats; 256 slots, but OLMo 3 without `--paged`
takes what fits (96 on W1, 120 on W2).

| | W1 before | W1 | W1 `--paged` | W2 before | W2 | W2 `--paged` |
|---|---|---|---|---|---|---|
| Qwen3 0.6B | 21,660 | 21,910 | 23,880 | 22,490 | 22,410 | 21,980 |
| Llama 3.1 8B shape | 8,690 | 9,030 | 9,410 | 8,030 | 8,010 | 7,960 |
| OLMo 3 7B | 4,150 | 4,160 | 5,490 | 3,630 | 3,620 | 2,850, then 3,750 |

- **`paged=True`** (off by default) gives sequences cache pages of 128 tokens as they
  grow; samples share a prompt's full pages. Out of pages, the newest rollouts wait in
  cpu memory and resume with the same tokens. On W1 with every limit told to the
  scheduler as 1,024, OLMo 3 still gained 27%.
- It loses 1 to 2% on W2 for the small models. On OLMo 3's W2, 40 rollouts were parked and
  the first pass was slow, probably from allocating pinned memory; `expected_use=1.0`
  parks none: 3,590.
- FlexAttention reads the pages with its own decode kernel. The mask may only compare
  page numbers: looking up a key's position made the kernel 15 to 30% slower. And the
  cache must be written by indexing it, not a view of it, or compiled code copies all of it.
- Dense models also got batch sizes at 3/4 (192, 96): +1% and +4% on W1. A cold warmup
  takes about 10 s instead of 4.
- Where an 8B step goes (256 slots holding 512 tokens, 17.5 ms): attention 40%, matmuls
  52%. The cache is read at about 3.3 of a nominal 3.9 TB/s.
- OLMo 3 is slow because it has 32 kv heads: 512 KiB per token, four times Llama 3.1 8B.

## 2026-12-24: first GPU runs

H100 NVL, torch 2.14.1+cu132, uncommitted trees (torchure 4655a81 plus the
`decode-state` changes). Other GPUs on the box were busy with these same tests.

**Correctness** (`tests/gpu_check.py`, small models, all six pass). fp32: compiled,
recorded steps give the reference decoder's tokens. Whole step recorded for every model.

**Throughput**, Qwen3-0.6B, real weights, bf16, `--compile`, output tokens/s:

| | ummm | vLLM 0.35.0 (torch 2.14.0) | |
|---|---|---|---|
| W1 | 21,270 | 23,560 | interleaved, 2 x 2 repeats |
| W2 | 22,080 | 21,120 | 2 repeats, one engine after the other |
| W3 (32 slots) | 1,930 | 2,010 | the same |

W1 on random weights: Kimi 4B 6,200, Inkling2 2B 3,900 (batch sizes in quarters).

- Halving batch sizes instead of quartering: +5% on W1. Kept for dense models only:
  a cold compile took 337 s (Kimi) and 476 s (Inkling2) with six sizes.
- Prefill is 1% of W1 and 16% of W3.

**Drift**, mean |delta logprob| in bf16, real sizes, random weights:

| | engine vs trainer | trainer vs itself, same batch | trainer bf16 vs fp32 |
|---|---|---|---|
| qwen3 0.6B | 0.0064 | 0 | 0.0077 |
| kimi | 0.013 | 0.012 | 0.018 |
| inkling2 | 0.36 | 0.34 | 0.36 |

The moe models' bf16 forward is not repeatable on a GPU, and an untrained
Inkling2 amplifies that. Measure it again on a trained one before using it for rl.

**GRPO** (`examples/grpo.py`, Qwen3-0.6B, 128 rollouts a step): reward 0.61 -> 1.0
(seed 0) and 0.69 -> 0.99 (seed 1) in 40 steps; 0.61 to 0.84 without trend at lr 0.

**Open: one unexplained crash.** An Inkling2 check died once with a CUDA illegal
memory access, in the first bf16 generate. About 45 later runs, cold and warm, were
clean. Out-of-bounds reads in the relative bias were suspected and ruled out: torch
bounds the query index itself.

**Changed on the way**: finished slots are read at a fixed lag, so the same requests make
the same batches; Kimi and Inkling2 prefill in few shapes from the first call. Eager bf16
sdpa is not always bitwise repeatable, compiled steps of dense models were.

## 2026-12-23: first engine

Covers M1 to M3, M3.5, the FSDP half of M5, M6 and M7 of `INFERENCE_SCOPE.md`,
and M4's example with its CPU task. M0's review stop was skipped, on the owner's
"go ahead".

**Evidence so far is CPU, fp32 only.** The box's GPUs were busy. Nothing below had
run on CUDA at that point.

### Where the code departs from the scope

- **Compile per layer, record per step** (8.3 compiled the whole step). Layers of
  a kind share compiled code, so a 48-visit looped model compiles a few functions
  and not 48 copies. The python between layers costs nothing on replay, because the
  CUDA graph covers the whole step. Prefill stays eager.
- **All slot state is on the device**, sampling parameters and stop ids too, so a
  step has no inputs or outputs and one graph pair (forward, sample) per batch size
  is enough. The CPU reads which slots are active up to two steps late; finished
  slots switch themselves off, so late is safe. The idea is from
  [resin](https://github.com/ekzhang/resin) (no code taken).
- **A few batch sizes**, each a quarter of the last, and the last long rollouts move
  into a smaller one. The scope had this under M9.
- **No `scheduler.py`.** Admission is about 40 lines and lives in `engine.py`.
- **Compact MLA from the start** for Kimi; expanded is there to test against.

### Found while building

- FlexAttention's decode kernel (torch 2.14.1) needs a power of two of query heads
  per KV head, otherwise the slower general kernel is used, silently. Our
  example configs satisfy it except Inkling2, whose 12 / 4 is 3.
- Given a list of "full" blocks, that kernel splits its work over the reserved cache
  and not the filled part. So every visible block goes in the partial list, at the
  price of evaluating the mask in it. Worth measuring: `bench/attention.py`.
- Flex on CPU can't return the logsumexp Inkling2's sink needs; that case uses the
  dense backend, so the pair flex + sink is only covered by `tests/gpu_check.py`.
- Compiled sdpa recompiled for every cache length when the cache was cut to its
  longest row. Compiled code now always sees the whole cache.

### GRPO example, tiny CPU task (`tests/grpo.py`)

Mean reward, first to last steps. Negative weights in the fused loss were checked
against plain autograd first.

| seed | lr 3e-3 | lr 0 |
|---|---|---|
| 0 | 0.241 -> 0.711 | 0.238 -> 0.271 |
| 1 | 0.267 -> 0.752 | 0.261 -> 0.248 |
| 2 | 0.238 -> 0.694 | 0.234 -> 0.245 |

What was awkward, and is fixed: samples of a request had to share one length, which
made W1 compute each prompt 8 times; a rollout did not say its temperature, so a
wrong one passed to `score` looked like drift.

### Known gaps

- `engine.stats` has prefill time but not decode apart from sampling (section 12
  asks for it): inside one recorded step they can't be timed separately.
- `load()` always builds an engine, also for a caller that wants only the model
  and tokenizer (`examples/grpo.py`).
- `warmup()` does not run a prefill, so the first batch is slower.
- Text stop strings are cut after generation, so the engine runs on past them.
- `repetition_penalty` and similar fields of `generation_config.json` are ignored.
- Expert-parallel, tensor-parallel and packed prefill are not supported.
- A failed `refresh_weights` may leave some weights new and some old: refresh again
  before sampling.
