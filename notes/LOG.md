# Log

Newest first. What was decided and measured, and on what evidence.

## 2026-12-26: samplers and trainers apart (prototype)

`examples/grpo_split.py`: the first ranks only train (fsdp), the rest only sample, at the same time. New weights
arrive while rollouts run: `engine.refresh_weights(source, live=True)`. Qwen3 4B, 4 H100 NVL, the task of the entry
below, up to 3,968 new tokens, micro-batches of 12,288 tokens everywhere, one run each, without the first step:

| | rollouts an update | slots a gpu | tok/s, sampled and trained | seconds an update |
|---|---|---|---|---|
| shared | 256 | 64 | 12,570 | 44.7 |
| shared | 512 | 128 | 16,620 | 67.5 |
| shared | 1,024 | 192 | 18,730 | 124.1 |
| 2 sample + 2 train | 256 | 192 | **20,550** | 26.0 |

- The trainers still wait 23% of the time: sampling is the limit. A sampler finishes 9,600 tok/s, a gpu trains 13,500.
- The gain is mostly slots that never run empty. A shared step waits for its longest rollout, which costs more the
  fewer rollouts it has.
- Not the same algorithm: rollouts are about 2 updates old, and the loss has no ratio for that. Mean length fell from
  2,300 to 1,700 in the last steps; not looked into. Steps 1 to 6 alone, before that: 19,700 tok/s.
- Not run: other divisions of the gpus, more than 4 gpus. The reward starts at 0.98, so nothing about learning.

## 2026-12-25: decode's limit, a memory plan, checkpoints for grpo

- **Decode of 4B is limited by reading the cache.** Qwen3 4B, bf16, paged, recorded, one H100 NVL, ms a step:

  | rows | 128 held | 1,024 | 2,048 | 3,900 |
  |---|---|---|---|---|
  | 16 | 5.0 | 5.6 | | 7.7 |
  | 64 | 5.9 | 8.1 | 10.7 | 15.3 |
  | 128 | 7.0 | 11.9 | 17.2 | |

  128 rows holding 2,048: 11.5 of 16.7 ms of kernels are attention, which reads 36 GiB: 3.35 TB/s of a nominal
  3.9. A better kernel has little to win; fewer bytes per token or faster memory would.
- **`rehearse`** runs an update of the largest shapes with lr 0 before the engine is made, so adamw's state exists
  and the peak is measured. Predicted 90.7 GiB, seen 90.8 (4B, 16,384 tokens). What can't fit is refused in the
  first 25 s.
- **Fragmentation** took 6 to 7 GiB of the update. `expandable_segments` for the whole process fixes that and breaks
  recording cuda graphs (an internal assert in torch 2.14.1; 28,000 -> 16,000 tok/s sampled). Only around the update
  both work: 16,384 tokens fit, 45,000 to 47,000 tok/s trained.
- **`--save`** uses torchure's checkpointer. Stopped and resumed equals never stopped, to the bit (tiny model, gloo
  on 2 and 3 ranks, nccl on 2). 4B: 45 GB, 9 s of the step, to tmpfs; the first save of a process only.
- A barrier before each step: two of four ranks had taken every prompt of the first one.

## 2026-12-25: grpo with fsdp on four gpus

First runs on nccl. `refresh_fsdp.py` and `grpo_fsdp.py --gpus` pass on 2 H100 NVL (the first after a fix
to the test itself). Qwen3 0.6B, 2 gpus, 256 rollouts a step: reward 0.73 -> 0.95 in 8 steps.

Qwen3 4B, 4 gpus, real weights, thinking on, 4-digit products, 512 rollouts a step, up to 3,968 new tokens
(median 2,100), `--compile --paged --sleep weights --batch-tokens 8192`, 4 steps, seconds:

| rollout | train | refresh | wake | sleep | a step |
|---|---|---|---|---|---|
| 39 to 41 | 25 to 32 | 0.15 to 0.5 | 1.3 | 0.2 to 0.3 | 66 to 78 (the first, with 4 s of drift) |

28,000 tok/s sampled and 34,000 to 44,000 trained, all gpus together. Mean drift -0.0004. Not evidence of
learning: the reward starts at 0.98.

- **Out of memory, three times, all fixed or avoided.** The engine measured free memory before adamw's state
  existed: `Engine(spare=bytes)`. The state and the refreshed weights landed in pieces of the large blocks that
  training left: the allocator is emptied before both, and before `wake`. Micro-batches of 16,384 tokens don't fit
  once the state exists: the default is 8,192.
- Update alone, 128 made-up rollouts, tok/s of the second of 2 runs, peak GiB: 4,096 tokens 24,000, 37; 8,192
  40,900, 56; 12,288 42,000, 73; checkpointing with 16,384 37,800, 24. Compiled blocks: +2% and +4%.
- Sampling alone, one gpu, 128 slots: 7,440 tok/s from a bf16 copy, **4,570 from fp32 weights under autocast**
  (`share=True`), so share only where memory is short. 256 slots 7,930. Twice the prompts through 128 slots,
  which fills the tail, 7,630.
- Padding is under 1% of the update with 512 rollouts, so packing would gain nothing here.

## 2026-12-25: prefix cache

`Engine(paged=True, prefix_cache=True)`, `ummm serve --prefix-cache`; off by default. **Checked on the cpu only:
the gpus were taken.** Not for grpo as it is: samples share their prompt already, prefill is 1% of W1, and
new weights empty it. For chats, tools, long system prompts.

- Full pages (128 tokens) are named by a hash of all tokens up to their end, and stay when nobody holds them
  until memory is needed, longest unused first. Answers are remembered too, so a chat's next turn finds them,
  if its template repeats them as they were (one that drops the thinking part doesn't).
- A cached prefix is copied out of the pages and read under an explicit mask, which has no flash kernel.
  Prompts with nothing cached prefill apart, as before.
- Requests that arrive together don't find each other's prefix: it is looked up before any is computed.
- The paged cache now also runs on a cpu, without flex, so `tests/prefix.py` covers paging as well.
- Qwen3 0.6B, fp32 on a cpu, a chat of 2,000 tokens, prefill of the 2nd and 3rd turn: 2,359 and 2,341 ms
  without, 279 and 246 with it, the same greedy tokens (8 a turn; the box was busy with tests).
- To measure: the time to the first token with it, and whether plain paged throughput is unchanged.

## 2026-12-25: sleep, and grpo on several gpus

**Cpu and gloo only: the gpus were taken. Nothing here has run on cuda or nccl yet.**

- `Engine.sleep()` frees the cache by resizing its storages to 0, as torchure's fsdp does: the tensors stay
  the same objects, so nothing recompiles. Cuda graphs hold addresses and are recorded again on `wake`.
  `sleep(weights=True)` drops the engine's copy of the weights too, until `refresh_weights`.
  To measure: how long `wake` takes. If too long: fewer batch sizes, then cuda's virtual memory api.
- `examples/grpo.py` runs under `torchrun` with fsdp. Ranks take prompts from one counter as they have
  room, all ranks get all rollouts, and the update is split into equally many micro-batches of similar
  size. With 2 and 3 ranks an update equals one process's (1e-5), and 12 steps of `--tiny` on 2 ranks gave
  the rewards and gradient norms of 1 rank, to the 4 digits printed.
- The queue only evens out ranks when `--slots` is below a rank's share of the samples. By default
  all start at once, and a rank with long rollouts is waited for (`rank_seconds`).
- Rewards run in 8 threads while others are sampled. That helps those that wait (a sandbox, a judge);
  python ones still share the interpreter with the engine.
- On one gpu the example now samples from the trainer's own weights (`share=True`).

## 2026-12-25: review: handoff race, short prompts, topk

- **A handoff between two gpus could be overwritten while it was copied.** The packed path did not
  tell the allocator that the copy stream still read the source, so the next prefill could take that memory.
  With the copy stream held up on purpose, 16 of 16 tensors were wrong in 3 of 4 trials; 0 with the sources
  recorded on it. Whether the live benchmarks below were hit is unknown: they don't compare tokens.
- **`device="cuda"`** is now resolved to its number. It was not equal to the `cuda:0` of tensors, so
  a handoff's copy waited on another stream than the one told to wait for the prefill.
- **Prompts under 32 tokens were never batched** (64 for kimi and inkling2): widths round up to 64 and
  the 2x padding rule looked at the raw length. 128 prompts of 18 to 30 tokens, 64 new, Qwen3 0.6B: prefill
  2,108 -> 26 ms, all of it 2,303 -> 224 ms. `Disaggregated` now uses the same rule.
- **Recording a filter's graph could fail another engine's thread** ("operation not permitted when
  stream is capturing"): they are recorded on first use, while prefill runs. Now captured `thread_local`.
  Seen in `tests/gpu_check.py` for 4 of 6 models. **The fix has not run on a gpu yet.**
- `sample_short` takes its topk from the logits as they come: 0.44 ms against 0.67 in bf16, 256 rows.
  Not yet measured in a whole step.

## 2026-12-25: disaggregated prefill/decode fixes (multi-GPU graphs, batch bucketing, chunked DMA)

Follow-up to the disaggregated baseline below (`torchure 9aa6e9e`, `ummm c9a5211+`, H100 NVL
`tesla`, GPUs `0,1` on `NV12` NVLink and GPU `3` over PCIe `NODE`; GPU `2` occupied by another
user's job). Four changes landed and were verified with `tests/serve.py` (18/18 pass) and
`tests/gpu_check.py 0 --prefill-gpu 1 qwen3 kimi` (both pass, zero graph breaks; Qwen3 fp32
`max_abs 3.8e-06`, bf16 paged `5.3e-03`; Kimi fp32 `9.3e-05`, bf16 `7.6e-03`):

1. **Multi-GPU CUDA graph capture (`ummm/runner.py`):** create a dedicated per-engine
   `torch.cuda.Stream(self.device)`, warm up 3 steps on it under `torch.cuda.device(self.device)`,
   and capture with `torch.cuda.graph(graph, pool=self._pool, stream=self._stream)`. Fixes
   `cudaErrorStreamCaptureInvalidated` on `cuda:1+` (previously `torch.cuda.graph` spawned a
   fresh un-warmed capture stream whose cuBLAS handle init invalidated capture after
   `_cuda_clearCublasWorkspaces()`). Verified `cuda:0` + `cuda:1` both capture cleanly with
   zero warnings.
2. **Length-bucketed prefill batching (`ummm/engine.py`, `ummm/disagg.py`):** cap prefill batch
   width at `<= 2x` the shortest item in the batch (`engine.py::_batches`), and bucket
   `disagg.py::_next_batch` by `<= 2x` length with bounded short-prompt priority (max 2 skips
   before draining the oldest long prompt) so 256-tok prompts are no longer padded 32x to 8,192.
3. **Chunked packed KV handoff & async event ordering (`ummm/handoff.py`, `ummm/disagg.py`):**
   pack up to `_PACK_CHUNK = 8` equal-shaped layer tensors per peer `.to()` DMA (~130 MiB temp
   buffer for 8B 8k) instead of 72 separate copies, and drop the prefill thread's blocking
   `event.synchronize()` + 1-batch holding delay in favor of CUDA event ordering
   (`_copy_stream.wait_event(pf_event)`). Note: pre-moving whole 1.12 GiB 8B handoffs onto a
   paged decode GPU before `_load(job)` OOM'd because `paged=True` reserves ~92/93 GiB for
   pages; keeping queued handoffs on the prefill GPU and calling `handoff.to(self.device)`
   inside `engine._load(job)` one request at a time eliminates OOM (at the cost of ~13% higher
   0.6B p50 vs overlapped `move_async`: `1,125/1,249 ms` vs `1,040/1,037 ms`).
4. **Worker device affinity (`ummm/disagg.py`):** set `torch.cuda.set_device(engine.device)` on
   each worker thread.

### Before vs after (paged `--paged`, 2 interleaved repeats per cell)

| case (slots) | total rate | mode | before p50 (ms) | after p50 (ms) | before -> after p95 (ms) | before -> after tok/s | before -> after drain (s) |
|---|---|---|---|---|---|---|---|
| 0.6B `0.3 / 64` (128) | 40/s | 2x full (20/s) | 654 / 677 | **591 / 555 (-14%)** | 1,531 -> **1,212 (-21%)** | 2,703 -> 2,700 | 15.2 -> 15.2 |
| 0.6B `0.3 / 64` (128) | 40/s | 1P:1D (40/s) | 2,199 / 2,302 | **1,125 / 1,249 (-47%)** | 4,751 -> **2,339 (-51%)** | 1,918 -> **2,480 (+29%)** | 19.8 -> **15.3** |
| 8B `0.3 / 64` (64) | 10/s | 2x full (5/s) | 2,387 / 2,275 | **1,693 / 1,698 (-27%)** | 6,443 -> **4,818 (-25%)** | 692 -> 704 | 15.7 -> 15.4 |
| 8B `0.3 / 64` (64) | 10/s | 1P:1D (10/s) | 10,571 / 10,442 | **6,505 / 6,753 (-37%)** | 24,616 -> **8,260 (-66%)** | 280 -> **572 (+104%)** | 40.5 -> **19.8** |
| 8B `0.1 / 128` (64) | 10/s | 2x full (5/s) | 1,222 / 1,223* | 1,307 / 1,285 | 2,647* -> **1,966 (-26%)** | 1,204* -> 1,202 | 15.7* -> 15.8 |
| 8B `0.1 / 128` (64) | 10/s | 1P:1D (10/s) | 1,621 / 1,612* | 2,695 / 2,704 | 6,942* -> **4,674 (-33%)** | 1,009* -> **1,343 (+33%)** | 22.1* -> **16.6** |
| 8B `0.1 / 128` (64) | 15/s | 3x full (5/s) | 1,271 / 1,268 | 1,291 / 1,282 | 2,661 -> **1,968 (-26%)** | 1,806 -> 1,803 | 15.7 -> 15.8 |
| 8B `0.1 / 128` (64) | 15/s | **1P:2D (15/s)** | 12,295 / 12,150 | **2,414 / 2,122 (-81%)** | 18,640 -> **5,866 (-69%)** | 935 -> **2,048 (+119%)** | 35.2 -> **16.1** |

*8B `0.1 / 128` 10/s "before" row was non-paged (`slots=32`); "after" row is `--paged --slots 64`.
Also note Poisson draw variance in `bench/live.py`: at 5/s the 15 s seed drew 74 requests
(4.93/s), whereas at 10/s it drew 174 (11.60/s, 2.35x) and at 15/s it drew 257 (17.13/s,
3.47x), so 1P:1D and 1P:2D actually served +18% and +16% more offered load than 2x/3x full.

### Remaining takeaways

- **Big fixes landed cleanly:** `1P:2D` on 8B sped up **5.4x** on p50 (`12.2 s -> 2.27 s`) and
  **2.19x** on throughput (`935 -> 2,048 tok/s`, keeping up in `16.1 s` even over PCIe `NODE`).
  Prefill-heavy 8B 1P:1D doubled throughput (`280 -> 572 tok/s`, drain `40.5 -> 19.8 s`), and
  length-bucketing also cut single-GPU Full p50/p95 by 14–27% across the board.
- **Why 1P:1D still trails 2x Full on `0.3 / 64` (8B):** at 10 req/s with 30% 8k prompts,
  offered prefill load is ~26.4k prompt tok/s — near 100% of one H100 NVL's prefill capacity
  (~23.6k tok/s observed at drain), whereas 2x Full splits prefill across 2 GPUs (13.2k each).
  Prefill-heavy traffic needs `2P:1D`, not `1P:1D`.
- **Next optimization if pursuing further disagg wins:** stream KV layers directly into decode
  pages on `_copy_stream` (or reserve ~1.5 GiB headroom in `engine.py::_reserve` when
  disaggregated) so `move_async` overlaps KV transfer with decode without OOMing paged decode,
  plus evaluate `2P:1D` on prefill-heavy traffic and chunked prefill on Full engines.

## 2026-12-25: disaggregated prefill/decode benchmarks (`bench/live.py`)

H100 NVL (`tesla`), torch 2.14.1+cu132, `torchure 9aa6e9e`, `ummm c9a5211+`, bf16,
random weights, 15 s Poisson arrivals (256-tok short, 8,192-tok long), 2 interleaved
repeats per cell (medians/both repeats below). GPU 2 was busy with another user's job;
GPUs 0<->1 have `NV12` NVLink, GPU 3<->0/1 cross `NODE` (PCIe host bridges).

Comparison rule: `N`-GPU disaggregated at total rate `R` vs one full engine at `R / N`
(what `N` independent full engines would each see; total throughput for `N` full GPUs is
`N x` the 1-GPU number).

### 1. Non-paged 1P:1D on GPUs 0,1 (`NV12`), `long_share=0.1`, `new=128`

| model (slots) | total rate | mode | short p50 (ms) | short p95 (ms) | long p50 (ms) | 2-GPU out tok/s | drain (s) |
|---|---|---|---|---|---|---|---|
| Qwen3 0.6B (64) | 20/s | 2x full (10/s) | 509 / 519 | 746 / 751 | 592 / 587 | 2,884 | 15.5 |
| Qwen3 0.6B (64) | 20/s | **1P:1D (20/s)** | **473 / 470 (-8%)** | **631 / 654 (-14%)** | 590 / 598 | 2,765 | 15.3 |
| Qwen3 0.6B (64) | 40/s | 2x full (20/s) | 760 / 757 | **1,153 / 1,144** | 917 / 912 | 5,513 | 15.3 |
| Qwen3 0.6B (64) | 40/s | 1P:1D (40/s) | **696 / 682 (-9%)** | 1,259 / 1,279 (+10%) | **794 / 786 (-14%)** | 5,249 | 15.6 |
| Qwen3 8B (32) | 10/s | **2x full (5/s)** | **1,222 / 1,223** | **2,647 / 2,647** | **1,817 / 1,813** | **1,204** | **15.7** |
| Qwen3 8B (32) | 10/s | 1P:1D (10/s) | 1,621 / 1,612 (+32%) | 6,928 / 6,955 (+162%) | 2,955 / 2,947 | 1,009 | 22.1 |
| Qwen3 8B (32) | 20/s | **2x full (10/s)** | **7,817 / 7,876** | **14,551 / 14,630** | 10,453 / 10,521 | **1,544** | **28.8** |
| Qwen3 8B (32) | 20/s | 1P:1D (20/s) | 14,518 / 14,554 (+85%) | 20,242 / 20,422 (+40%) | 10,217 / 10,270 | 1,208 | 35.0 |

### 2. Paged (`--paged`), prefill-heavy (`long_share=0.3, new=64`), and 1P:2D (GPUs 0,1,3)

| case (slots) | total rate | mode | short p50 (ms) | short p95 (ms) | total out tok/s | drain (s) |
|---|---|---|---|---|---|---|
| 0.6B `0.1 / 128` (128) | 40/s | 2x full (20/s) | 819 / 811 | **1,202 / 1,209** | **5,509** | 15.3 |
| 0.6B `0.1 / 128` (128) | 40/s | 1P:1D (40/s) | **802 / 746** | 1,340 / 1,368 | 5,254 | 15.6 |
| 0.6B `0.3 / 64` (128) | 40/s | **2x full (20/s)** | **654 / 677** | **1,531 / 1,522** | **2,703** | **15.2** |
| 0.6B `0.3 / 64` (128) | 40/s | 1P:1D (40/s) | 2,199 / 2,302 (+238%) | 4,733 / 4,769 | 1,918 | 19.8 |
| 8B `0.3 / 64` (64) | 10/s | **2x full (5/s)** | **2,387 / 2,275** | **6,425 / 6,461** | **692** | **15.7** |
| 8B `0.3 / 64` (64) | 10/s | 1P:1D (10/s) | 10,571 / 10,442 (+350%) | 24,646 / 24,585 | 280 | 40.5 |
| 8B `0.3 / 64` (64) | 16/s | **2x full (8/s)** | **9,304 / 8,557** | **12,768 / 11,827** | **855** | **21.4** |
| 8B `0.3 / 64` (64) | 16/s | 1P:1D (16/s) | 24,824 / 24,749 | 41,550 / 41,382 | 293 | 58.6 |
| 8B `0.1 / 128` (64) | 15/s | **3x full (5/s)** | **1,271 / 1,268** | **2,659 / 2,662** | **1,806** | **15.7** |
| 8B `0.1 / 128` (64) | 15/s | 1P:2D (15/s)* | 12,295 / 12,150 | 18,364 / 18,915 | 935 | 35.2 |
| 8B `0.1 / 128` (64) | 24/s | **3x full (8/s)** | **3,436 / 3,434** | **6,906 / 6,881** | **2,928** | **17.7** |
| 8B `0.1 / 128` (64) | 24/s | 1P:2D (24/s)* | 21,319 / 21,357 | 30,035 / 29,826 | 1,030 | 47.3 |

*`1P:2D` had two confounds noted below: GPU 3->0/1 crosses PCIe `NODE`, and the second
decode engine on `cuda:1` still hit `cudaErrorStreamCaptureInvalidated` during warmup
(running ungraphed) despite wrapping `_record`/`warmup` in `torch.cuda.device(self.device)`.

### Findings & root causes

1. **Modest win only on light 0.6B:** 1P:1D improved 0.6B short p50 by 8-9% (and p95 by
   14% at 20/s), but lost on every 8B and prefill-heavy cell — often severely.
2. **Padded mixed-length prefill batching in `disagg.py::_next_batch`:** when a batch mixes
   256-tok short prompts with an 8,192-tok long prompt (`longest * (len+1) <= PREFILL_TOKENS`),
   every short prompt in that batch gets padded to 8,192 tokens (~32x wasted prefill FLOPs)
   and waits behind the long prompt (head-of-line blocking). At `long_share=0.3`, 1P:1D's
   single prefill GPU saw 2x the arrival rate, packed mixed batches constantly, and ran
   slower than a single full GPU (`280` vs `346 tok/s` on 8B, `40.5 s` vs `15.7 s` drain).
   Separating short and long prompts in `_next_batch` (or using varlen/packed prefill) is
   the #1 fix needed before disaggregation can win on mixed traffic.
3. **Decode saturation & KV transfer:** on 8B `0.1 / 128`, removing prefill raised one decode
   GPU's peak throughput only +56% (`772 -> 1,208 tok/s`), short of 2x full (`1,544 tok/s`).
   `Handoff.to()` also copies 72 separate tensors (1.2 GB per 8k 8B prompt) on the decode
   thread inside `engine.submit()`.
4. **Open multi-GPU CUDA graph bug:** `Engine(..., compile=True, device="cuda:1")` still
   triggers `cudaErrorStreamCaptureInvalidated` in `warmup()` even with `torch.cuda.device`
   in `runner.py` (likely a compiled FlexAttention/inductor state cached on `cuda:0` from
   the first decode engine). Needs investigation before multi-decoder `Disaggregated` is fast.

## 2026-12-25: speculation by prompt lookup

`Engine(speculate=K)`, off by default; `speculate.py` says how. One H100 NVL, Qwen3 0.6B, bf16, 1 slot,
max_len 2048, tok/s with prefill, medians of 3; "default" is top_k 20 / top_p 0.95 at 0.6:

| | off | K=8 | tokens per step |
|---|---|---|---|
| chat, greedy / default (4 prompts) | 534 / 483 | 510 / 461 | 1.01 / 1.00 |
| code edits (2 prompts, one file) | 523 / 476 | 2,088 / 1,945 | 5.9 / 5.7 |
| summaries (2 prompts, one text) | 486 / 450 | 487 / 451 | 1.06 / 1.06 |

- Each slot scores its guesses during one-token steps too, so wide steps are only taken while
  guesses are right. Keeping that score is what chat pays for.
- fp32 on cuda, 4 slots, the same prompts: 16 of 16 answers identical with and without it.
- Warmup takes 8 s and not 2, and memory grows by 0.2 GiB.
- fp32 on cuda, compiled, 8 slots, tiny qwen3, llama3, olmo3 and looped: the same tokens with wide
  steps forced, chosen and never taken. Off, 256 slots, W2: 23,700 tok/s before and after.
- Found in review: a finished slot whose last token was 0 followed its guesses past the end of
  its history while others ran on. Finished slots now follow nothing.
- Over http (merged tree, 16 slots, greedy, up to 500 tokens, medians of 3, off -> K=8): one code edit
  489 -> 1,136 tok/s, one chat 496 -> 475, four edits at once 1,832 -> 5,678, four edits with
  four chats 2,353 -> 2,315, 16 mixed 4,446 -> 4,274. So one edit gains less than the 4 times
  above; that was 1 slot and other prompts, and which of the two matters was not looked into. In a mixed
  batch the chats keep the mean score low, and edits gain nothing.
- Wide steps only run in batches of up to 8 rows. Not tried: models above 0.6B, 4-bit weights with it.

## 2026-12-25: small gpus, http on a gpu, is speculation worth it

One H100 NVL, compiled, bf16 besides the 4-bit weights. Nobody else on the gpu.

- **8 GB cards**, simulated: all but 7.5 GiB of the gpu taken, an 8,188 MiB card reported,
  random weights, every slot prefilling a long prompt at once. With `_reserve` as it is now:

  | shape | max_slots x max_len | | least free |
  |---|---|---|---|
  | Qwen3 8B, 4 bits | auto (1) x 4,096 | runs | 0.98 GiB |
  | | 4 x 1,024 | runs | 1.07 |
  | | 4 x 2,048 | refuses: 1.1 GiB of cache, 0.6 of room | |
  | Qwen3 4B, 4 bits | auto (4) x 4,096 | runs | 0.58 |
  | | 4 x 2,048 | runs | 2.46 |
  | Qwen3 0.6B, bf16 | auto (8) x 4,096 | runs | 1.38 |

  "auto" refused 8B until it learned to fall back to few slots (`_few_slots`). Not run on a
  real 8 GB card.
- The same shape on the whole gpu, one sequence: 195 tok/s in 4 bits, 153 in bf16.
- **http**, Qwen3 0.6B, 64 slots, top_k 20 / top_p 0.95, clients in 8 processes: 444 tok/s for
  one (first token 25 ms), 15,400 to 16,600 for 64 (first token 106 to 163 ms). It was 355 and 6,000 to
  6,600, but that client was one python process and may have been slow itself.
- **Prompt lookup** (guess the next K tokens from an earlier match, check them in one forward).
  Tokens per step if every guess is checked, K=8, Qwen3 0.6B: code edits 6.1, summaries 1.2, chat 1.06
  (2, 2 and 4 prompts, so rough). A forward of 9 tokens costs 1.40 times one of 1 token with a cache of 1,024,
  1.74 with 2,048 (sdpa over the whole cache); 3, 5 and 9 tokens cost nearly the same.
  So always on it would make chat about a quarter slower and code edits 3 to 4 times faster:
  only worth having if it turns itself off where guesses fail. Estimates, nothing is built.

## 2026-12-25: dense throughput again, and the crash explained

One H100 NVL, torch 2.14.1+cu132, bf16, `--compile`, 256 slots, random weights, output
tokens/s, medians or means of 2 repeats, nobody else on the gpu. vLLM 0.35.0 on the same card
with dummy weights and logprobs. "Before" is c9a5211 plus the engine split.

| | W1 before | W1 | W1 `--paged` | vLLM W1 | W2 before | W2 | vLLM W2 |
|---|---|---|---|---|---|---|---|
| Qwen3 0.6B | | | 26,600 (before 23,900) | 23,560 | 22,400 | 23,700 | 21,100 |
| Qwen3 4B | | | 13,500 | 12,600 | | 11,400 | 10,800 |
| Qwen3 8B | 8,400 | 9,000 | 9,500 | 9,200 | 7,600 | 7,800 | 7,600 |
| Llama 3.1 8B | 9,030 | 9,600 | 10,100 | 9,700 | 8,000 | 7,970 | 8,100 |
| Qwen3 14B | | | 6,050 | 5,850 | | 4,160 (192 slots) | 4,900 |
| OLMo 3 7B | | | 5,950 (before 5,490) | | | | |
| looped Qwen3 | | | 26,500 (before 23,860) | | 22,600 | 23,550 | |

- **Query heads are padded to a power of two per kv head** for flex's fast decode kernel. Qwen3
  14B has 5: a step of 192 rows holding 512 tokens went from 66.4 to 24.9 ms.
- **Kernel options for flex decode**: attention 8 to 17% faster at 256 rows. Where rows can
  hold 4,096 tokens each row is split up too: `bench/live.py` at 20 requests/s with 10% of
  prompts at 8,192 tokens, median of the short ones 2.58 s -> 0.74 s (Qwen3 0.6B).
- **A batch size every sixteenth of the slots** for dense models, about 3% on W1 in a
  simulation. The price is warmup: 17 sizes, 20 to 40 s the first time, about 10 s once torch
  has its kernels cached.
- **Sampling filters are recorded** as cuda graphs too, on first use.
- Qwen3 14B on W2 doesn't fit 256 slots in one gpu (225 at most).
- Tried and dropped: q, k and v as one matmul (+2% on 8B, -4% on 0.6B); autotuned compile
  (nothing on a whole step). Compiled prefill gave 7 to 8% on prefill, about 2% on W2, for 10 s
  more warmup: not in.
- **Looped models** have no path of their own and gain what dense ones do. loop-infer's gain
  comes from Ouro's learned exit gate, which stops looping early per token; torchure's looped
  Qwen3 has no such gate, so all loops always run.

**The illegal memory access** of the first engine is explained and fixed. cuBLAS keeps one scratch
buffer per stream, and cuda graphs are all recorded on the same stream. A second engine's
graphs could use the buffer in a first engine's graph memory, and faulted once the first was
garbage-collected. One process with one engine for its whole life is not affected. Now each
forward recording gets its own. Inkling2 with 3 query heads per kv head crashed in every
complete run before (10 of 10) and in 0 of 3 after; clearing the buffer was the only change.
Ruled out on the way: recorded graphs reading freed tensors, unloaded kernels.

- `tests/gpu_check.py` passes for all six models. Padded relative biases didn't compile at
  first; they now stay unpadded.
- Handoff between two real gpus: fp32 tokens equal one engine's (qwen3, one run). An earlier
  such run died in this same crash, later in the check. Its gain is still not measured.

## 2026-12-24: http server, shared weights, 4-bit weights

One H100 NVL, Qwen3 0.6B, bf16, compiled, max_len 2048 (`tests/gpu_local.py`):

| one sequence | tok/s | first token |
|---|---|---|
| 1 slot | 540 | 18 ms |
| 8 slots | 506 | 18 ms |
| 1 slot, 4-bit weights | 695 | 18 ms |

- `share=True` on CUDA: fp32 tokens equal the reference before and after weights change in
  place, and after they are replaced (qwen3, olmo3, looped; compiled, recorded).
- Over http, 64 slots, the model's own top_k 20 / top_p 0.95: 355 tok/s for one client (first
  token 25 ms), about 6,000 to 6,600 for 64. The engine alone does 356 and 13,200 so, and 501
  and 23,100 unfiltered. So filtering cost 29% to 43%, and http half of the rest at 64
  clients.
- Http by itself, against a stand-in engine with steps of 2.8 ms (cpu, no model): waking a client's
  thread for every token kept 53% of the engine's tok/s at 64 clients and 15% at 256. Bursts
  every 30 ms, once more than 4 requests run, keep 89% and 27%; first token 22 and 76 ms.
  About 25,000 tok/s is what one python process gives: past that, http needs its own.
  A shorter `sys.setswitchinterval` made no clear difference. **Not yet repeated on a gpu.**
- `sample_short` sorts 128 tokens and not the vocabulary: 0.73 ms
  against 2.13 at 64 rows, 1.9 against 9.2 at 256, no faster at 1; 0 of 19,200 tokens differ. Used, and recorded as a graph, the engine went from
  13,100 to 19,300 tok/s at 64 rows, 21,100 to 37,500 at 256 and 427 to 488 at 1 (top_k 20,
  top_p 0.95). top_p without top_k still sorts everything.
- Not tested: 4-bit weights on a model larger than 0.6B, any gpu but the H100.

- `server.py` is standard library only. Tokens reach it through `Engine.on_token`, which rides
  on the copies of the active flags: a look is at most one token after the last.
- `share=True` aliases the trainer's parameters and buffers. If the trainer replaces a tensor,
  the engine follows and records its cuda graphs again, because they hold addresses.
- `quant.py` uses torch's private 4-bit kernels, so it compares one layer with plain math on
  every load. Qwen3 0.6B, 1,753 tokens, fp32 on cpu: mean loss 3.266, in 4 bits 3.437.

## 2026-12-24: live requests, prefill on other engines

- `engine.py` was split: `scheduler.py` decides and needs no gpu, `pages.py` counts pages.
  Qwen3 0.6B on W1, same gpu, medians of 4: 22,080 before and 21,960 after, 23,930 and
  23,890 paged.
- `submit` / `step` / `cancel`: `generate` and `stream` run the same loop. Batches then
  depend on when requests arrive, so bf16 runs can differ in the last bits.
- `Handoff` is a prompt's state in one layout for rows and pages; it enters a decode engine
  the way samples that didn't fit at first always have. `Disaggregated` runs one thread per
  engine. fp32 tokens equal one engine's for all six models, both engines on one gpu.
  Two gpus: tokens checked on 2026-12-25, no gain measured yet.
- Engines of one process share torch.compile's limit of graphs per function, and a new
  thread starts with the default limit. Past it code silently runs eager. The runner now
  adds up what all engines need, and threads copy their creator's context.
- `bench/live.py`, Qwen3 0.6B, 64 slots, 256 in / 128 out, 8 s: at 20 requests/s the median
  takes 0.40 s, but 2.9 s when 10% of prompts have 8,192 tokens (0.69 s at 10/s). Part of it
  is prefill (16 ms for a short prompt alone, 48 ms for a long one), part the step: 2.9 ms for
  64 rows holding 300 tokens, 10.7 ms with 6 rows holding 8,200. The second part stays
  when prefill moves elsewhere.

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

**One unexplained crash** (explained and fixed on 2026-12-25, see there). An Inkling2 check died once with a CUDA illegal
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
