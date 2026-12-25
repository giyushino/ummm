# Inference engine scope

2026-12-23. Written against torchure `e076e78`. No engine code exists yet.

This document is self-contained so it can be handed to an agent working in the
new repo. That repo is a sibling of torchure:

```
~/nvim/torchure     the training stack (exists)
~/nvim/ENGINE       the engine (new). ENGINE is a placeholder for the repo and
                    package name; replace it everywhere once a name is picked
```

How to read the claims here:

- **[code]** checked by reading torchure at the commit above.
- **[math]** arithmetic from shapes in the code or configs.
- **[guess]** expected, not measured. Do not repeat it as a fact; measure it.

Line numbers are left out on purpose, since torchure is moving. Find things by
symbol name, and trust the code over this file.

---

## 1. What we are building

**If torchure can train it, ENGINE can sample from it.** The engine runs the
same `nn.Module` that was trained. There is no second copy of the
architecture, no weight-name mapping and no Hugging Face export in between.

It is a Python library for high-throughput batched generation, mainly for RL
rollouts, and also for evaluation and chat. The same engine is also meant to
work as a **standalone library**: load a supported Hugging Face model and
generate, with no setup (section 5, milestone M3.5). RL comes first when the
two conflict.

Three properties set it apart. Every design choice should serve at least one:

1. **No port.** A new architecture becomes sampleable by declaring what state
   it carries between tokens, plus a few lines where that state is used.
2. **Measured agreement with training.** Every rollout token carries the
   logprob it was sampled with. A test compares those against the training
   forward, per model and per backend, and the gap is a tracked number.
3. **Small and readable.** Plain PyTorch first. A custom kernel has to earn
   its place, and the PyTorch version stays as the reference.

### Why this and not something else

- "Small readable engine" is taken: [nano-vLLM](https://www.morphllm.com/nano-vllm)
  is about 1,200 lines.
- "Bitwise-identical training and inference" is an active field:
  [vLLM + TorchTitan](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference),
  [SkyRL IsoExec](https://vllm.ai/blog/2026-08-21-isoexec),
  [Miles](https://www.lmsys.org/blog/2025-11-19-miles).
- One definition shared by trainer and sampler also exists for particular
  models. A small engine organized around it for *arbitrary* architectures
  (looped, recurrent, hybrid) did not turn up in a quick search. That is weak
  evidence of novelty, so do a proper search before claiming it publicly.

### Goals

| | goal |
|---|---|
| G1 | Sample every causal LM in torchure: Qwen3, Llama 3, OLMo 3, looped Qwen3, Kimi K3.1, Inkling2 |
| G2 | Continuous batching with fixed tensor shapes |
| G3 | Many samples per prompt, with the prompt computed once |
| G4 | Correct per-token logprobs and a drift test in CI |
| G5 | Run in the trainer's process and take its weights directly |
| G6 | A working single-GPU GRPO loop as proof that the API is right |
| G7 | Good throughput on Hopper and Blackwell, the target hardware |
| G8 | Standalone use: supported model families load by name and run with no tuning |

### Non-goals

- An HTTP server, an OpenAI-compatible API, multi-tenant scheduling, latency SLAs.
- *Arbitrary* Hugging Face models. Popular families are added natively to
  torchure, one at a time. There is no fallback to `transformers` model code.
- Quantization, LoRA serving, speculative decoding.
- Asynchronous or disaggregated RL, and weight swaps in the middle of a rollout.
- Writing KV caches to disk. To resume a paused rollout, prefill its token ids again.
- Bitwise-identical logprobs. We measure and bound the gap (section 9).
- Diffusion LMs, the DiT and the VLM.
- Beating vLLM at general serving.

---

## 2. Facts about torchure the design depends on

### Models [code]

| model | state carried between tokens | complication |
|---|---|---|
| Qwen3, Llama 3 | KV per layer | none; the easy case |
| OLMo 3 | KV; 3 of every 4 layers see only a 4096-token window | windowed layers need less memory |
| looped Qwen3 | KV per layer **visit** | `LoopedCore` runs the same modules `num_loops` times, and each visit has different keys and values |
| Kimi K3.1 | KDA layers: a `(H, D, D)` fp32 matrix and three short-conv tails. MLA layers: KV | recurrent state, MoE, attention residuals |
| Inkling2 | KV per visit, plus four short-conv tails per visit | relative position bias, attention sink, MoE, three passes through the core |

State that looks as if it needs caching but does not: attention residuals
(Kimi), depth mixes and cross-pass messages (Inkling2). They mix values at the
*same* token position across depth, so a one-token forward recomputes them.

### Other facts that matter [code]

- **`CachedDecoder`** (`torchure/inference/kv_cache.py`) handles only Qwen3 and
  Llama 3. It re-implements the block forward by hand, uses left padding, and
  slices `[:end]`, so its shapes change every step.
- **The unmasked training path** for Qwen3 is SDPA with `is_causal=True`.
  FlexAttention is used for document masking, for OLMo 3's windowed layers on
  CUDA once the sequence is longer than the window, and for Inkling2 on CUDA.
- **SDPA with a boolean mask cannot use the flash backend.** Combined with
  `enable_gqa=True` it may fall back to the slow math path [guess].
- **`_kda_scan` never computes its final state.** It starts from zeros and its
  loop stops one chunk early. It already treats zero-padded steps as no-ops.
- **KDA has a Triton kernel** (`kda_triton.py`), as do QK-norm + RoPE
  (`rope_triton.py`) and the fused loss. `triton_kernels: false` disables all
  of them through `torchure/kernels.py`.
- **MoE dispatch** (`sort_by_expert`, then `F.grouped_mm`) is
  compiler-disabled in Kimi. On CUDA only bf16 takes the fast grouped path.
- **FSDP** swaps `param.data` between an fp32 shard and a gathered buffer, using
  forward and backward hooks. Weights are gathered in `fsdp.param_dtype`, bf16
  by default. Shards may be padded.
- **`router_bias`** in the MoE layers is a *buffer* that `balance_step` changes
  every optimizer step. It decides routing, so it is part of the weights.
- **The fused loss already supports RL.** `fused_linear_cross_entropy` takes
  per-token `weights`, and writes per-token losses (negative logprobs) into
  `token_loss`.
- **The trainer replaces `block.forward`** with a compiled version on the live
  model, and FSDP and TP install hooks on it.

### Three traps

1. **Do not pack several prompts into one row for prefill.** Document masks
   isolate attention, but KDA state and short convs would leak from one prompt
   into the next. Use right-padded rows.
2. **Do not decode through FSDP's hooks.** That would gather the whole model
   for every generated token.
3. **Do not free the KV cache between rollout phases without thinking about
   CUDA graphs.** A recorded graph holds fixed memory addresses, so freeing and
   reallocating means recording it again (section 8).

---

## 3. Two repos, one direction of dependency

```
ENGINE  ──imports──>  torchure
torchure never imports ENGINE at module load
```

| lives in torchure | lives in ENGINE |
|---|---|
| the state protocol (`torchure/models/decode_state.py`) | slot storage and memory planning |
| each model's `decode_plan()` and its state calls | scheduler, sampler, engine loop |
| a slow, simple reference implementation of the protocol | fast attention backends, compile and CUDA graphs |
| an API to read full weights out of FSDP | the inference copy of the weights |
| tests that reference decoding equals the full forward | drift tests, benchmarks, the GRPO example |

**Why the protocol belongs in torchure:** the model files have to call it. If
ENGINE owned it, the two packages would import each other.

**What torchure gets:** the reference implementation can eventually replace
`CachedDecoder` and give `chat.py` cached decoding for every model, without
depending on ENGINE. Keep `CachedDecoder` until that replacement passes its tests.

### Setup

- uv, and **Python 3.12 or newer** (`>=3.12,<3.15`). Develop on 3.14 and run CI
  on both 3.12 and 3.14.
- **This is blocked on torchure**, which still requires `==3.14.*`. See
  "Python version" below.
- Editable path dependency:

  ```toml
  [tool.uv.sources]
  torchure = { path = "../torchure", editable = true }
  ```

- **uv sources are not inherited from a path dependency.** Repeat torchure's
  torch indexes and `cu132` / `cpu` groups here, pinned to the same torch
  version (2.14.1 today). Two torch builds would make drift numbers meaningless.
- No other runtime dependencies. vLLM and SGLang, used for comparison, get
  their own environments.
- CI checks out both repos and pins a torchure commit in a file. Bump it on purpose.
- Changes to torchure are separate commits there, and follow its `AGENTS.md`:
  standalone test scripts, each new test named in `ci.yml`, no weakened tests.

### Python version

torchure's 3.14 requirement is not needed for performance. torch 2.14.1 has
wheels for 3.12 and 3.13, so the torch and CUDA builds stay the same. The
default 3.14 build also still has the GIL; only the separate free-threaded
build (`3.14t`) can drop it, and nothing here depends on that.

`docs/install.md` in torchure lists what blocks 3.12:

| blocker | where | fix |
|---|---|---|
| `from compression import zstd` (3.14) | `dataloader/replay.py`, `dataloader/sources.py`, `tests/data_sources.py` | fall back to `backports.zstd` |
| `itertools.batched(..., strict=False)` (3.13) | `dataloader/mixture.py` | drop the argument; `False` is the default |

Then set `requires-python = ">=3.12,<3.15"` and add the dependency
`backports.zstd; python_version < "3.14"`. That document reports 20 suites
passing on 3.12 and 3.13 with these edits. torchure has changed since, so rerun
them, and add a 3.12 CI job. Do not go below 3.12: `itertools.batched` does not
exist there.

If ENGINE starts before this lands, use 3.14 and relax it afterwards. Do not
use 3.13+ features in ENGINE in the meantime.

### Proposed layout

```
ENGINE/
  engine.py       Engine: the public API and the main loop
  request.py      Request, Rollout, SamplingParams
  scheduler.py    which request goes in which slot, and when
  slots.py        fixed-shape storage for every state kind
  attention.py    attention backends behind one function
  sampler.py      logits -> token and logprob
  weights.py      the inference copy of the weights, and how to refresh it
  load.py         standalone front door: name -> model, tokenizer, engine (M3.5)
  runner.py       prefill and decode steps, compile, CUDA graphs
tests/            standalone scripts
bench/            workloads, the vLLM comparison
examples/grpo.py
notes/            dated log, as in torchure
```

Aim for under 2,000 lines without tests. Treat this as pressure toward
simplicity, not a hard limit.

---

## 4. The state protocol

This is the most important interface in the project. Get it right on paper for
all six models before writing engine code.

### 4.1 Declaring state

A model returns one entry per layer **visit**, in execution order. A looped
model therefore returns more entries than it has layers.

```python
# torchure/models/decode_state.py

@dataclass(frozen=True)
class KVSpec:
    """keys and values, one pair per past token."""
    heads: int                  # kv heads
    key_dim: int
    value_dim: int
    window: int | None = None   # a query sees itself and window - 1 before it

@dataclass(frozen=True)
class ConvSpec:
    """the last kernel - 1 inputs of a causal conv."""
    width: int
    kernel: int

@dataclass(frozen=True)
class RecurrentSpec:
    """a fixed-size tensor per sequence, replaced at every token."""
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32

class LanguageModel(nn.Module):
    def decode_plan(self) -> list[dict[str, KVSpec | ConvSpec | RecurrentSpec]]:
        raise NotImplementedError(f"{type(self).__name__} doesn't support decoding")
```

This follows the existing `tp_plan()` / `cp_plan()` / `pp_plan()` pattern.

| model | plan |
|---|---|
| Qwen3, Llama 3 | `[{"kv": KVSpec(K, d, d)}] * layers` |
| OLMo 3 | the same, with `window=4096` on the sliding layers |
| looped Qwen3 | prelude, then core layers x `num_loops`, then coda |
| Kimi, KDA layer | `{"q": ConvSpec(W, 4), "k": ConvSpec(W, 4), "v": ConvSpec(W, 4), "s": RecurrentSpec((H, D, D))}` |
| Kimi, MLA layer | `{"kv": KVSpec(H, nope + rope, v_dim)}`; the compact form is in 6.4 |
| Inkling2 visit | `{"kv": KVSpec(K, d, d, window), "k": ConvSpec, "v": ConvSpec, "attn_out": ConvSpec, "ffn_out": ConvSpec}` |

### 4.2 Using state

`forward` gains one optional argument. **`state=None` is today's training path
and must stay unchanged.**

```python
class DecodeState(Protocol):
    position_ids: torch.Tensor        # (B, S): real position of each input token
    valid: torch.Tensor | None        # (B, S) bool: False on right padding; None = all real
    def visit(self, index: int) -> "VisitState": ...

class VisitState(Protocol):
    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None) -> torch.Tensor:
        """append k and v, then attend: each query sees its own row's earlier
        tokens and itself. q (B, H, S, d); k, v (B, K, S, d)."""
    def conv(self, name, x) -> torch.Tensor:
        """x (B, S, W) with the kernel - 1 previous inputs in front, giving
        (B, S + kernel - 1, W). keeps the new tail."""
    def read(self, name) -> torch.Tensor: ...
    def write(self, name, value) -> None: ...
```

Rules:

- **S tokens are always appended after whatever the state holds.** Prefill is
  the case where it is empty, decode is S = 1, and chunked prefill needs no new
  concept.
- **The model never sees the storage layout.** No capacity, slot index, page or
  mask appears in a model file. That is what lets us add ring buffers, paging or
  a kernel later without touching models.
- **State must end up as if padding had never been there.** KV writes, conv
  tails and recurrent state all stop at each row's last real token.
- **Positions come from `state.position_ids`** when a state is given, not from
  `positions()`.

In a model file it looks like this:

```python
def forward(self, x, cos, sin, attention_mask=None, state=None):
    Q, K, V = self.project_qkv(x, cos, sin)
    if state is None:
        out = self.scaled_self_attention(Q, K, V, attention_mask)
    else:
        out = state.attend("kv", Q, K, V)
    return self.o_proj(self.combine_heads(out))
```

### 4.3 Per-model work in torchure

**Qwen3, Llama 3, OLMo 3.** Thread `state` through `DenseDecoder.forward`,
`run_block`, the block and the attention. OLMo's window comes from its spec.

**Looped Qwen3.** Loop `r`, core layer `j` is visit
`prelude + r * core_layers + j`; the coda follows. `decode_plan` reads the
current `num_loops`, so changing it means building a new engine. Refuse
`state_init_std > 0`, which adds random noise to every forward.

**Kimi, KDA.**
- Replace the zero left-pad in `_conv` with `state.conv(...)`.
- Give `_kda_scan` an optional initial state, and have it return the final one.
  The final state needs all `n` chunk updates, where today it does `n - 1`.
- On right padding, set `k = 0`, `beta = 0` and `log_alpha = 0`. The step then
  neither writes nor decays, so the state at the end of the row is the state at
  its last real token. `_kda_scan` already pads its last chunk this way.
- For one token, use the update in `_kda_reference`, including its `D ** -0.5`
  scaling of q. Keep it in fp32.
- `kda_scan_triton` also starts from zero. Take the PyTorch path whenever a
  state is passed. Extending the kernel comes later.

**Kimi, MLA.** Start with expanded keys and values. Refuse `dsa_topk`.

**Kimi and Inkling2, MoE.** The FFN carries no state. `load` is only counted
when grad is enabled, so sampling does not disturb balancing.

**Inkling2.**
- `ShortConv` uses `state.conv(...)`. Dynamic taps come from the current token,
  so they need nothing extra.
- `attend` takes `rel_logits` and `sink`. Bias is indexed by true token
  distance, never by storage index. The two differ once a ring buffer is used.
- The log scaling past position 8192 must use `state.position_ids`, not `S`.

### 4.4 The reference implementation

`ReferenceState`, in torchure, is the simplest code that satisfies the
protocol: dense tensors, explicit masks, plain SDPA, no compile, about 150
lines. **It exists to be obviously correct.** Fast code is tested against it,
and it is tested against the full forward.

---

## 5. Engine API

```python
engine = Engine(
    model,                       # a torchure model, on the device
    max_slots=256,               # sequences decoded at once
    max_len=2048,                # prompt + completion, per slot
    dtype=torch.bfloat16,
    stop_ids=(eos_id,),
)

rollouts = engine.generate([
    Request(prompt_ids, n=8, max_new_tokens=1024,
            sampling=SamplingParams(temperature=1.0), seed=0),
])

engine.refresh_weights(source)   # after an optimizer step
```

```python
@dataclass
class Rollout:
    request: int              # index into the list passed to generate
    sample: int               # 0 .. n - 1
    prompt_ids: list[int]
    tokens: list[int]         # includes the stop token, if there was one
    logprobs: list[float]     # one per token
    finish_reason: str        # "stop" | "length"
    weight_version: int
```

- **`generate` takes token ids and returns token ids.** Tokenizers, chat
  templates and stop strings go in a thin layer on top, reusing
  `torchure/inference/chat.py`.
- Results come back in request order. A streaming iterator can be added later;
  design the loop so that it is easy.
- Check at construction that the requested slots fit. Print the memory plan,
  and fail with the largest `max_slots` that would fit.
- Reject a request with `len(prompt) + max_new_tokens > max_len` up front. No
  silent truncation.
- `weight_version` is a plain counter. Nothing else in v1 depends on it.
- Refuse `refresh_weights` while any request is running.

### Standalone use

A thin layer over `Engine`, for people who do not use torchure to train:

```python
llm = ENGINE.load("Qwen/Qwen3-0.6B")
llm.generate("The capital of France is")
llm.chat([{"role": "user", "content": "hi"}])
```

- **`Engine` never knows where weights came from.** `load` builds a torchure
  model through `torchure/models/hf_import.py` and hands it over.
- **The promise is "these families work with zero setup", not "any model".**
  An unsupported model fails *before* downloading weights, and the error names
  the reason and the supported families.
- **No required settings.** Pick the dtype, `max_slots` and `max_len` from the
  model config and free GPU memory. Print what was chosen; allow overrides.
- Take the chat template, stop tokens and sampling defaults from the model repo.
  Those defaults often set top-k or top-p, so RL must not go through this path
  (see "What `logprobs` means").
- Work immediately without compiling. Compilation is opt-in, for speed.

`hf_import.py` handles Qwen3 and Llama today. It refuses some Llama variants,
such as any `rope_type` other than `default`. A new family needs a model file in
torchure, a weight mapping, `decode_plan()`, and a logit check against
`transformers`. It then becomes trainable as well, which is why this is
preferred to wrapping `transformers`.

The pitch is **easy, hackable, and the same model code you train with**. Ease
alone will not set it apart from vLLM, SGLang, llama.cpp or Ollama.

### What `logprobs` means

It is `log_softmax(logits / temperature)` at the chosen token, in fp32, **before
any top-k or top-p filtering**.

- For RL, require `top_k=0` and `top_p=1`. Otherwise the recorded value is not
  the probability the token was sampled with.
- Use temperature 1 for RL in v1, because the fused loss has no temperature.
  For models without a logit softcap, dividing the final hidden state by T gives
  the same result if other values are needed.
- With greedy decoding, report the temperature-1 logprob.
- `logit_softcap` (Inkling2) applies before temperature.

---

## 6. State storage and memory

### 6.1 Fixed slots

Each state kind is one preallocated tensor per visit, with the slot as its first dimension:

```
KV          (slots, kv_heads, capacity, dim)   x 2
conv tail   (slots, kernel - 1, width)
recurrent   (slots, *shape)
length      (slots,)      tokens currently held
```

A request takes a slot, keeps it until it finishes, and the next one overwrites
it. Reuse resets conv tails, recurrent state and length to zero. Old KV can
stay, because the length hides it.

The cost is that every slot reserves `max_len` tokens however few it uses. **Log
the fraction of KV memory actually in use.** That number decides whether paging
is worth building.

### 6.2 Prefill: right-padded, in width buckets

- Pad on the right to the next width in a small set, such as 128, 256, 512,
  1024 and 2048. This bounds the number of compiled shapes.
- Causal models give correct outputs at real tokens under right padding. Only
  the *saved state* needs care.
- Read the logits at each row's last real token.

### 6.3 Many samples per prompt

1. Prefill each unique prompt **once**.
2. Copy its state into `n` slots: KV up to the prompt length, plus conv tails
   and recurrent state.
3. Sample `n` different first tokens from the same logits.

This works for every model, because all samples branch at the same point. It
saves prefill compute but not memory, since each slot has its own copy.
Matching *arbitrary* shared prefixes is harder for recurrent models, because
you need a saved state at exactly the branch point. It is out of scope for v1.

### 6.4 Memory budget [math]

State in bf16, except the fp32 KDA matrix:

| model (torchure example config) | growing state | fixed state per sequence |
|---|---|---|
| Qwen3 0.6B: 28 layers, 8 KV heads, d 128 | 112 KiB / token | none |
| looped Qwen3: 28 visits over 8 layers of weights | 112 KiB / token | none |
| OLMo 3 7B: 32 layers, 32 KV heads | 512 KiB / token without windows | none |
| Kimi 4B: 21 KDA + 7 MLA layers | 70 KiB / token expanded, 4.4 KiB compact | 21 MiB KDA + 0.7 MiB conv |
| Inkling2 2B: 48 visits, 4 KV heads | 96 KiB / token without windows | conv tails, small |

What this tells us:

- Qwen3 0.6B at 2,048 tokens is 224 MiB per slot, so 256 slots need 56 GiB.
  That fits an 80 GB H100 only if little else is there.
- **Looped models pay for visits, not layers.** Weights shrink; the cache does not.
- **KDA state is constant but not small:** 1 MiB per layer per sequence. At 256
  slots Kimi needs about 5.4 GiB before any KV.
- OLMo 3 at 8,192 tokens needs 4 GiB per sequence stored in full. Ring buffers
  for the windowed layers cut that to 2.5 GiB.

**Compact MLA.** Instead of expanded per-head keys and values, cache the
normalized 256-dim latent and the 64-dim rope key. That is 16x smaller. It is
exactly equivalent to attention with a single shared KV head:

```
query  (per head)  cat(q_nope @ W_k_head^T, q_rope)    256 + 64
key    (shared)    cat(latent, k_rope)                 256 + 64
value  (shared)    latent                              256
then per head:     out @ W_v_head
```

Keep the original scale, `(nope + rope) ** -0.5`. Do this after expanded MLA
passes its tests, and test one against the other.

---

## 7. The main loop

### Scheduler

```
while work remains:
    if enough slots are free and requests are waiting:
        prefill a batch of unique prompts, copy into slots, sample first tokens
    decode one token for every slot
    collect finished rows, free their slots
```

- First in, first out. RL cares about total throughput, not per-request latency.
- "Enough" is a threshold, so we do not stop for a prefill whenever one slot
  opens. Start at 1/8 of the slots and tune it.
- Admit requests in groups, so that a prompt's `n` samples start together when
  they fit. When `n` exceeds the free slots, keep the prefilled state until the
  rest are placed.
- Idle slots still run, with their output ignored. **Log slot occupancy.** At
  the end of a batch, a few long rollouts can leave most slots idle. If that is
  expensive, add smaller compiled batch sizes and move the survivors into them.

### Sampler

- Runs on the GPU in fp32 and returns the token and its logprob.
- **Randomness belongs to the request, not the batch.** Derive one uniform
  number per token from `(seed, sample, position)` with an integer hash, then
  sample by inverse CDF. The same request then gives the same tokens whatever
  it was batched with, up to small logit differences between batch shapes.
- Check the inverse CDF at a vocabulary of 150k+. An fp32 cumulative sum may be
  too coarse in the tail, in which case use fp64 for that step.
- Stop tokens are checked on the GPU. Stop strings belong to the text layer.

### Keeping Python out of the way

Let the CPU read tokens one step behind the GPU. A row that stopped may run one
extra step, and that token is dropped. Build the simple synchronous loop first
and keep it as a debug option, because off-by-one bugs live here.

---

## 8. Making decode fast

### 8.1 Order of attack

1. Static shapes: `(slots, 1)` for every decode step.
2. `torch.compile` over the whole decode step.
3. CUDA graphs.
4. A good attention backend.
5. Reading results one step late.
6. Custom kernels, only if a profile says so.

### 8.2 Attention backends

One function, several implementations, chosen by config:

| backend | role |
|---|---|
| `reference` | SDPA with an explicit mask. The correctness baseline, and the CPU path |
| `flex` | FlexAttention with a `BlockMask` built from per-slot lengths. **Expected default on CUDA** [guess] |
| `triton` | does not exist; see 8.5 |

FlexAttention is the bet because it handles different lengths and windows
without changing tensor shapes, can skip unused blocks of the cache, and leaves
a path to paging. Things to verify early:

- Single-token decode performance with GQA, on **both** Hopper and Blackwell.
- That the `BlockMask` can be rebuilt each step from GPU tensors, with fixed
  shapes and no recompile. torchure's `causal_block_mask` and `_doc_block_mask`
  show how to build one directly.
- That it works inside a CUDA graph.

Do not assume it reduces drift. Qwen3 trains through SDPA, and single-token
decode probably compiles to a different Flex kernel from training anyway [guess].

### 8.3 Compile and CUDA graphs

- **Compile the whole decode step, not each block.** One graph replay per token
  is the goal. The trainer compiles per block for reasons (FSDP hooks, shared
  graphs) that do not apply here.
- **Pass state in a way that does not recompile per layer.** A different Python
  object per visit may add guards. If compile time is a problem on 48-visit
  models, fall back to per-block graphs that take the state as plain tensors.
- The caches are modified in place. Register them as buffers or mark their
  addresses as static, or CUDA graphs will copy them or refuse.
- Raise dynamo's recompile limit to cover every block kind and prefill width.
  Otherwise blocks silently run eager; torchure hit this and added
  `allow_compiled_graphs`.
- **Count recompiles and graph breaks, and fail a test if they grow after warmup.**
- Check that torchure's Triton custom ops run inside a CUDA graph.

**CUDA graphs and RL phases.** Graphs hold fixed addresses, but RL alternates
between rollouts and training, and training wants the memory back. Options:

| option | cost |
|---|---|
| A. keep the caches and inference weights allocated | memory; simplest |
| B. free them and record the graphs again each phase | time per phase, unmeasured |
| C. free them and decode without CUDA graphs | slower decode |

**Start with A**, since 0.6B-class models on Hopper and Blackwell have room.
Measure B before supporting models that need it.

### 8.4 MoE models

Kimi's dispatch is compiler-disabled, so its decode step will break into pieces
and cannot be one CUDA graph. The likely fix is a dispatch with fixed shapes:
replace `bincount` with a `scatter_add` into a fixed-size tensor, and check that
`grouped_mm` can be traced. At `slots x k` rows the arrays have constant size,
so this looks feasible [guess]. Accept eager decode for Kimi and Inkling2 at first.

### 8.5 Kernel policy

No custom kernel until there is a profile showing the hot spot. After that,
torchure's rules apply (`docs/architecture.md`, "Triton kernels"):

1. The PyTorch version stays beside it as fallback and reference.
2. A parity test covers it.
3. A switch turns it off.
4. An interleaved A/B shows **at least 3% end-to-end**, or a real memory saving.

One addition: **5. it passes the drift test.**

Likely order, if it comes to that: paged attention, then KDA prefill with an
initial state, then MoE dispatch. Triton before CUDA C++.

### 8.6 What to expect [math, with nominal bandwidth]

Each decode step reads the whole used cache once. For Qwen3 0.6B with 128 slots
averaging 1,024 tokens:

- KV: 128 x 1,024 x 112 KiB = 15 GB. Weights in bf16: about 1.2 GB.
- H100 SXM at 3.35 TB/s: about 4.8 ms per step, a ceiling near **26k tokens/s**.
- B300 at roughly 8 TB/s: about 2 ms per step, a ceiling near **63k tokens/s**.

Real numbers will be lower. The point is the shape of the problem: at RL batch
sizes, **reading KV dominates, not matmuls and not weights**. Keeping weights in
fp32 would only add about 1.2 GB per step here, but it matters much more with
few slots or short contexts.

---

## 9. Drift: does the sampler match the trainer?

RL divides the probability a policy gives a token now by the probability it had
when sampled. If the sampler and the trainer disagree about the same weights,
that ratio is wrong before any learning happens.

Sharing the module removes *structural* differences: wrong norms, wrong rope,
missing scaling. It does not make results bit-identical, because batch shapes,
cached decoding and different attention kernels all change rounding.

### The test

1. Sample rollouts and keep their logprobs.
2. Run the same tokens through the **training** forward: no state, right-padded,
   the trainer's dtype and kernels.
3. Compare per token.

For step 2, `fused_linear_cross_entropy(..., token_loss=out)` under `no_grad`
gives negative logprobs directly. Leave `weights` unset, so that the values are
plain losses.

Report the mean and maximum of `|delta logprob|`, the mean of `delta` (bias is
worse than noise), and the largest `exp(delta)`.

| comparison | what it isolates |
|---|---|
| full forward vs reference decode, fp32 CPU | is the state logic right? |
| reference decode vs engine decode, fp32 CPU | is batching and slot reuse right? |
| training forward vs engine, bf16 CUDA | the number RL actually experiences |
| the last one with `triton_kernels` on and off | how much the kernels contribute |

### Thresholds

- **fp32 on CPU:** greedy tokens identical, and logits within 1e-4. torchure
  measured about 1e-6 between padded and unpadded batches, so a larger gap
  probably means a bug.
- **bf16 on CUDA:** do not invent a number. Measure each model, write it down,
  then fail CI-equivalent GPU checks at twice the recorded value.

### Known sources of drift

- **dtype regime.** FSDP gathers all weights in bf16, norm gains included. DDP
  keeps fp32 weights under autocast. The inference copy should match the regime
  the trainer uses.
- **Never call `.to(bfloat16)` on the whole model.** It would also convert
  buffers such as rope's `inv_freq` and `router_bias`. Cast parameters only.
- **MoE routing is discontinuous.** A rounding difference can pick another
  expert, so expect occasional large outliers. Look at the distribution, not
  only the maximum.
- **KDA** solves chunks in training and steps one token at a time in decode.
- **Random loop depth.** A looped model with `loop_dist` set trains at a random
  depth but samples at `num_loops`. Refuse it for RL.

---

## 10. Weights and the trainer

### The inference copy

Build a **second module instance** for inference rather than reusing the
trainer's. The live one carries FSDP and TP hooks, compiled forwards, and
weights that move between shard and gathered buffer.

- Build on the meta device, then `torchure.core.meta.materialize`.
- Parameters in the trainer's compute dtype (bf16), buffers in their own.
- **Tied weights stay tied.** `materialize` handles this; test it.
- `refresh_weights` copies into the same tensors, so addresses and compiled
  graphs stay valid.
- Copy buffers too. `router_bias` changes every step. Rope buffers come from
  `rope.init_buffers()`.

This costs one extra bf16 copy of the model: about 1.2 GB for 0.6B, 14 GB for 7B.

### Sources

| trainer | how to refresh |
|---|---|
| one GPU, or DDP | copy and cast from the live parameters |
| FSDP | gather one unit at a time and copy it in. Never holds a second full copy |
| HSDP | the same, along `dp_shard` only |
| TP | gather each tensor along its shard dim (later) |
| checkpoint on disk | `Checkpointer.load_model`, as in `torchure/inference/common.py` |

This needs a small API in torchure:

```python
FSDP.full_params(dtype) -> Iterator[tuple[str, torch.Tensor]]
```

It is collective, so every rank must iterate it. It yields true shapes with
padding removed. It runs only between steps, when every parameter points at its
shard; `FSDP.shard_dim_of` already asserts that condition.

### One RL step

```
1. refresh_weights()                       collective under FSDP
2. each rank samples its own prompts       no communication during decode
3. compute rewards and advantages
4. train on (tokens, logprobs, advantages)
5. optimizer step, balance_step
```

Each rank holds a full inference copy and works alone. That covers every
model that fits on one GPU. Tensor-parallel decode is later work, because
torchure's TP collectives are compiler-disabled and would split the decode
graph around every region.

Between ranks the slowest one sets the pace, so **log per-rank rollout time**.

---

## 11. Milestones

Each one has an exit criterion. Nothing is done until its test passes. T marks
work in torchure, E in ENGINE.

### M0. Agree on the interface

- [ ] E: repo skeleton, dependency on torchure, lint, CPU CI that imports a model.
- [ ] T: `decode_state.py` with the specs and protocols, no behavior.
- [ ] Write `decode_plan()` on paper for all six models, and pseudocode for
      Kimi's and Inkling2's forwards using the protocol.

**Exit:** the pseudocode needs nothing the protocol lacks, and the owner has
reviewed the interface.

### M1. Correct decoding, slowly (T)

- [ ] `ReferenceState`.
- [ ] `state` through Qwen3, Llama 3, OLMo 3 and looped Qwen3.
- [ ] A toy recurrent model, or one KDA layer, to exercise `conv`, `read` and
      `write` before the real Kimi work.
- [ ] `tests/decode_state.py`, with a step in `ci.yml`.

**Exit:** on CPU in fp32, for each model, prefill plus N single-token steps
matches the full forward: same greedy tokens, logits within 1e-4. Covers ragged
prompts, prompts longer than OLMo's window (use a tiny window), and several
values of `num_loops`. Existing torchure tests still pass and the `state=None`
training path is unchanged.

### M2. A real engine, uncompiled (E)

- [ ] Slots, scheduler, sampler, `Engine.generate`.
- [ ] Prefill once and copy to `n` slots.
- [ ] Logprobs and the drift test.
- [ ] Checkpoint loading and a small CLI for a file of prompts.

**Exit:** output is identical to M1's reference whatever the slot count, request
order or neighbours. Slot reuse is tested explicitly by running long rollouts,
then short ones, in the same slots. Logprobs match the training forward.

### M3. Fast decode (E)

- [ ] `flex` backend, compiled decode step, CUDA graphs, late result reading.
- [ ] Benchmark harness (section 12) and a profile.
- [ ] bf16 drift baselines recorded for each model.

**Exit:** no recompiles after warmup, drift recorded, and results written up
against `CachedDecoder` and vLLM, including where we lose. Proposed bar for
moving on: **within 2x of vLLM on W1 with no custom kernels**. This is a chosen
target, not a prediction.

### M3.5. Standalone library (T + E)

Can run alongside M4 or after it. It must not delay M4.

- [ ] T: relax the Python floor to 3.12 (section 3), if not already done.
- [ ] E: `load`, `generate`, `chat`, and automatic sizing from free memory.
- [ ] T: scaled RoPE for Llama 3.x, then two or three more popular families.
      Pick them when we get here, by what people are using.
- [ ] Install instructions tested on a clean machine, for current and older
      NVIDIA drivers.

The CUDA build is likely the biggest install hurdle. torchure's default needs
driver 580 or newer. Its `cu126` group covers older ones for now, but
[PyTorch stops publishing CUDA 12.6 wheels from 2.15](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).

**Exit:** on a clean machine, install plus three lines of Python generates text
from every supported family with no settings. Logits match `transformers`. An
unsupported model and a model too large for the GPU both give a clear error.

### M4. GRPO on one GPU (E)

- [ ] `examples/grpo.py`: synchronous, colocated, one policy update per batch.
- [ ] A tiny-model CPU task with a trivial reward, for CI.
- [ ] Qwen3 0.6B on a simple verifiable task, on a GPU.

With a single update per batch the ratio starts at 1, so the policy gradient is
a weighted log-likelihood. The fused loss computes that already, with advantages
as `weights`. **First check that negative weights give correct gradients.** Note
that its mean divides by the number of valid tokens, not by the sum of weights.

Several updates per batch, clipping or a KL term need logprobs from the current
policy before the weights are known. Leave them until the simple loop works.

**Exit:** reward rises on three seeds and stays flat in a zero-learning-rate
control. Write down everything about the API that was awkward, then fix it.

**This comes before optimizing further or adding models. It is the test of
whether the API is right.**

### M5. Multi-GPU rollouts (T + E)

- [ ] T: `FSDP.full_params`, tested on gloo with uneven shards and tied weights.
- [ ] E: refresh from DDP, FSDP and HSDP; each rank samples its own prompts.
- [ ] Measure options A and B from section 8.3.

**Exit:** after an optimizer step, the inference copy equals the gathered
training weights exactly after the dtype cast. GRPO runs on two GPUs.

### M6. Kimi (T + E)

- [ ] T: KDA with initial and final state, conv tails, expanded MLA.
- [ ] E: conv and recurrent storage in slots, including reset and copy.
- [ ] Compact MLA, tested against expanded.

**Exit:** the M1 and M2 tests pass for Kimi, with prompt lengths on both sides
of the 64-token chunk and 16-token sub-block boundaries. Drift recorded.

### M7. Inkling2 (T + E)

- [ ] Relative bias, sink and log scaling in `attend`; four conv tails per visit.

**Exit:** the same tests, including prompts longer than the window and a config
with a small `log_scale_floor` so that scaling is exercised.

### M8. Memory, if measurements ask for it (E)

- [ ] Ring buffers for windowed layers.
- [ ] Shared prompt memory between samples of one request.
- [ ] Paged KV, only if logged KV utilization is poor on real workloads.
- [ ] Chunked prefill for long prompts.

### M9. Later

Tensor-parallel decode, custom kernels, static-shape MoE dispatch, smaller
compiled batch sizes for stragglers.

### Dependencies

M0 -> M1 -> M2 -> M3 -> M4 -> M5. M3.5 needs M3, and nothing depends on it.
M6 needs M2, and M7 needs M6's conv storage.
Kimi can start before M5 if architecture coverage matters more than scale.

---

## 12. Benchmarks

| | workload | why |
|---|---|---|
| W1 | 32 prompts x 8 samples, 256-token prompts, varied outputs up to 1,024 | typical GRPO batch; **the headline** |
| W2 | 256 requests, 512 in, exactly 512 out | no scheduling effects; raw decode speed |
| W3 | 32 requests, 8,192 in, 512 out | long context, KV-bound |
| W4 | W1 on looped, Kimi and Inkling2 | what others may not run at all |

For W1, fix the output lengths from a saved file and ignore stop tokens. Every
engine then does the same work.

**Report:** output tokens/s, prefill tokens/s, time in prefill, decode and
sampling, slot occupancy, KV utilization, peak memory, compile time (separately),
and drift. A faster number with worse drift is not simply a win.

**Rules, from torchure's experience:**

- Interleave A and B with repeats. Never run all of one, then all of the other.
- Report the steady state after warmup, both commits, and whether other GPUs were busy.
- Test Hopper and Blackwell separately, and do not extrapolate between them.
- For vLLM and SGLang: same weights through torchure's HF export, same dtype,
  versions recorded, and reasonable tuning for them too.
- Write up negative results and keep the old default.

**Hardware:** CPU for correctness. The laptop's RTX 4070 (8 GB) is enough to
develop on 0.6B and smaller. Rented H100s and B300s are for numbers. Check a GPU
is free before using it.

---

## 13. Tests

Standalone scripts, as in torchure. CPU tests run in CI in fp32; GPU checks are
one command to run by hand.

Beyond the milestone criteria, cover these, since they are where engines
usually break:

- [ ] a slot reused by a shorter request, with nothing left from the old one
- [ ] prompt lengths 1, bucket - 1, bucket and bucket + 1
- [ ] a rollout that ends on its first token
- [ ] a rollout that ends exactly at `max_len`
- [ ] more requests than slots, and `n` larger than the number of slots
- [ ] the same request alone and in a full batch gives the same fp32 tokens
- [ ] copies do not affect each other, or the original
- [ ] a refreshed weight changes the output, and a tied weight is still tied
- [ ] no recompiles after warmup
- [ ] sampled token frequencies match the softmax (statistical test)

---

## 14. Risks

| risk | early sign | response |
|---|---|---|
| The protocol does not fit Kimi or Inkling2 | M0 pseudocode needs special cases | fix it on paper, before M1 |
| FlexAttention decode is slow | M3 microbenchmark, especially on Blackwell | the backend is swappable; this justifies the first kernel |
| Whole-step compile is slow or fragile | long warmup, graph breaks | per-block graphs with tensor arguments |
| CUDA graphs conflict with training memory | OOM in M4 | option B or C in section 8.3 |
| MoE never becomes one graph | M6 profile | accept eager at first, then static dispatch |
| bf16 drift hurts learning | drift grows with rollout length | match dtypes, then kernels; consider recomputing logprobs with the training forward before the update |
| Two repos fall out of step | CI breaks on a torchure change | pinned commit, small protocol, tests on both sides |
| Standalone users pull it toward serving | requests for a server, quantization, more models | hold the non-goals until M4 is done, then decide |
| It delays torchure's own roadmap | no finished reference run | M1 and M2 pay off alone through eval and chat; stop there if needed |

Recomputing logprobs with the training forward is a useful fallback. It costs
one extra forward pass and hides the mismatch in the ratio, but the tokens were
still sampled from a slightly different policy.

---

## 15. Decisions

**Made.** Reopen these only with evidence:

| | decision | reason |
|---|---|---|
| D1 | The sampler runs torchure's modules | it is the point of the project |
| D2 | The protocol lives in torchure | avoids a circular import |
| D3 | State is keyed by visit | looped models |
| D4 | Right padding, no packed prefill | recurrent state would leak |
| D5 | Fixed slots before paging | simpler; paging needs evidence |
| D6 | A separate inference module instance | hooks, compile, dtype |
| D7 | FlexAttention is the first fast backend | static shapes with varied lengths |
| D8 | GRPO before more optimization | it tests the API |
| D9 | Synchronous RL only | small GPU counts |
| D10 | Also a standalone library, through a thin layer | little extra design; RL has priority |
| D11 | Popular families added natively, no `transformers` fallback | speed, readable code, and they become trainable |
| D12 | Python 3.12+, developed on 3.14 | easier install at no known performance cost |

**Open, for the owner:**

1. The name.
2. Where RL finally lives. The plan is for torchure to become an RL library, but
   ENGINE imports torchure. Either torchure imports ENGINE lazily as an optional
   extra, or RL becomes a third package on top of both. Until M4 is done, keep
   the loop in `ENGINE/examples`.
3. Whether the protocol's reference implementation should replace
   `CachedDecoder` in torchure's chat and eval right after M1.
4. Whether Kimi (M6) comes before multi-GPU (M5).
5. Which model families M3.5 supports.
6. Whether quantization or an HTTP server is ever in scope. Both are common
   requests for a standalone library; both are non-goals for now.

---

## 16. Instructions for the agent starting this

1. Read `AGENTS.md` in torchure. It covers the environment, tests and GPU
   etiquette, and it applies whenever you touch that repo.
2. Read these files there: `models/layers.py`, `models/dense.py`,
   `models/qwen3/qwen3.py`, `models/looped/looped.py`,
   `models/kimi_k31/kimi_k31.py`, `models/inkling2/inkling2.py`,
   `inference/kv_cache.py`, `inference/chat.py`, `parallelism/fsdp2.py`.
3. Check that the facts in section 2 still hold, and note any that do not.
4. **Do M0 only, then stop for review.** Deliver the specs, the protocols, the
   plan for all six models and the pseudocode for Kimi and Inkling2.
5. Do not start with the scheduler, a kernel or a benchmark.

While working:

- Change a torchure model as little as possible. If supporting decode seems to
  need a large edit, the protocol is probably wrong.
- Never weaken a test or a drift threshold to get past a milestone.
- Say what was run, what was only written, and what is a guess.
- Keep a dated log in `ENGINE/notes/`, including things that did not work.

