# ummm

yet again a new inference engine!

Samples from any causal LM that [torchure](https://github.com/giyushino/torchure)
can train, by running the training module itself. There is no second copy of the
architecture to keep in step, so a new model can be sampled as soon as it can
decode, and the logprobs you train on come from the model you train.

It is built for rollouts: many samples per prompt, offline batches, weights that
change every step. `ummm serve` puts the same engine behind an OpenAI-style API.

| works today | how it was checked |
|---|---|
| Qwen3, Llama 3 (with 3.1-style scaled RoPE), OLMo 3, looped Qwen3, Kimi K3.1, Inkling2 mini | same tokens as an uncached reference decoder, fp32 on CPU |
| compiled FlexAttention steps in recorded CUDA graphs | the same, on an H100 in fp32; bf16 drift is at the level of the trainer's own rounding |
| throughput | one H100 NVL, GRPO-shaped batch, `paged=True`: Llama 3.1 8B 10,100 tok/s (vLLM 0.35.0: 9,700), Qwen3 14B 6,050 (5,850) (`notes/LOG.md`) |
| GRPO | Qwen3-0.6B, two-digit products: 73% to 99% on fresh problems in 40 steps |
| multi-GPU refresh from FSDP | gloo on CPU only, not NCCL |

## Install

Clone torchure next to this repo, then:

```
uv sync --extra chat                                      # CUDA 13.2, driver >= 580
uv sync --extra chat --no-default-groups --group cu126    # older drivers
uv sync --extra chat --no-default-groups --group cpu
```

## Text in, text out

```python
import ummm

llm = ummm.load("Qwen/Qwen3-0.6B")
print(llm.generate("The capital of France is"))
print(llm.chat([{"role": "user", "content": "hi"}]))
for piece in llm.chat_stream([{"role": "user", "content": "hi"}]):
    print(piece, end="", flush=True)
```

```
ummm chat --model Qwen/Qwen3-0.6B
ummm generate --model Qwen/Qwen3-0.6B --prompts prompts.jsonl --out out.jsonl --compile
ummm generate --config run.json --step 5000 "Once upon a time"     # a torchure checkpoint
```

`ummm chat` streams its answers and shows the time to first token and tokens per second of
each. On a gpu it compiles before the first prompt; `--eager` skips that.

Settings come from the model's repo, and the number of parallel sequences from
free memory.

## Server

```
ummm serve --model Qwen/Qwen3-0.6B                      # http://127.0.0.1:8000/v1
ummm serve --model Qwen/Qwen3-4B --quantize int4        # 4-bit weights, for a small gpu
ummm serve --model Qwen/Qwen3-8B --quantize int4        # fits 8 GB, one request at a time
```

`/v1/chat/completions` and `/v1/completions`, streamed or not, for any OpenAI client.
It needs nothing beyond the install above. Requests share the batch as they arrive, and one whose client
hangs up is dropped. Fields that would change the answer and aren't supported (tools,
penalties, logprobs, ...) are refused, not ignored. It listens on localhost only unless
given `--host`; set `--api-key` then.

`--quantize int4` works for the dense models. It costs quality, most on small models:
Qwen3 0.6B's mean loss on 1,753 tokens of this repo's text went from 3.27 to 3.44. The
kernels are made for gpus; on a cpu they are slower than fp32.

`--prefix-cache` keeps the cache of finished requests while memory allows, so the next turn of a
chat, or a system prompt seen before, isn't computed again. For the dense models, not together with
`--speculate`.

`--speculate 8` guesses tokens ahead from what the text already contains, while the guesses
prove right. With Qwen3 0.6B on an H100, code edits got 2 to 4 times faster and chat 4 to 5%
slower. Edits that share the batch with as many chats gain nothing. The tokens are the same, up to rounding.

## Rollouts

The engine takes token ids and returns token ids with logprobs.

```python
from ummm import Engine, Request, SamplingParams

engine = Engine(model, max_slots=256, max_len=2048, stop_ids=(eos,), compile=True)

for step in range(steps):
    rollouts = engine.generate([Request(ids, n=8, max_new_tokens=1024, seed=step) for ids in prompts])
    ...                             # reward, loss, optimizer.step()
    engine.refresh_weights(model)   # or the FSDP object, or (name, tensor) pairs
```

`examples/grpo.py` is a complete loop, on one gpu or with FSDP on several (`torchrun`). Things worth knowing:

- **`logprobs` is the unfiltered `log_softmax(logits / temperature)`.** With top-k
  or top-p that is not the probability a token was drawn with, so RL should check
  `SamplingParams.is_exact`.
- **Match the trainer's dtype.** FSDP computes in pure bf16, which is the default
  here. DDP and one-GPU training use fp32 weights under autocast: pass
  `autocast=True`. `ummm.drift` measures what is left.
- **The engine keeps its own copy of the weights**, so training can go on while
  the model's modules carry hooks and compiled forwards.
- **`share=True` keeps no copy**: the engine reads the trainer's own tensors, so an
  optimizer step is visible at once and `refresh_weights()` only counts the version. For
  one gpu or DDP, in the trainer's dtype (fp32 weights: with `autocast=True`). Not for
  FSDP, whose parameters are shards, and don't train while requests run.
- **`max_new_tokens` can be a list**, one limit per sample; the prompt is still
  computed once.
- **A sample depends only on (seed, sample index, position)**, not on what else is
  in the batch, up to rounding in the logits.
- **`paged=True` fits more sequences** by giving them cache memory as they grow. Use it when
  most rollouts end well before `max_new_tokens`: +31% on a GRPO-shaped batch for OLMo 3 7B.
- **`engine.sleep()` gives the cache's memory to training**, and `engine.wake()` (or the next
  `generate`) takes it back. The weights can be refreshed in between; `sleep(weights=True)` drops
  the engine's copy of them too, until the next refresh. With `compile=True` waking records the
  cuda graphs again.
- **`prefix_cache=True`** (with `paged=True`) is for several turns with the same weights, as with
  tools. Samples of one request share their prompt without it.
- `compile=True` spends its time in the first `generate`, or in `engine.warmup()`: up to 40 s for
  256 slots the first time, about 10 s after that. Fewer `max_slots` take less.
- With FSDP, every rank builds an engine and samples its own prompts, and
  `refresh_weights(fsdp)` is collective.

## Live requests

Requests can also come and go while others run:

```python
index = engine.submit(Request(ids, max_new_tokens=256))
while engine.busy:
    for rollout in engine.step():       # rollout.request == index
        ...                             # submit or cancel(index) at any time, from this thread
```

`Disaggregated([prefill engines], [decode engines])` has the same interface and
computes prompts on other gpus than it decodes on, so that long prompts don't
hold up running requests. Its prefill engines are plain ones without `compile`:

```python
decode = Engine(model, max_slots=256, max_len=8448, compile=True)
prefill = Engine(model, max_slots=16, max_len=8192, device="cuda:1")
with Disaggregated([prefill], [decode]) as engine: ...
```

For GRPO batches use one full engine per gpu instead. What it gains and
where it loses is in `notes/LOG.md`.

## Another training stack

The engine only calls a small protocol, `torchure/models/decode_state.py`. A model
from elsewhere works if it has:

- `decode_plan()`: per layer visit, which caches it keeps
- `forward(ids, state=..., return_final_hidden=True)`, whose attention calls
  `state.attend(...)`, and whose positions come from `state.position_ids`
- `blocks`, `lm_head` and `logit_softcap`

Weights can come from any iterable of `(name, tensor)`.

## Tests

```
python tests/run_all.py                     # cpu, about a minute on a big machine
python tests/gpu_check.py 0 qwen3           # one gpu, refuses a busy one
python bench/run.py --workload W1 --model Qwen/Qwen3-0.6B --compile
python bench/live.py --rate 20              # latency of requests that arrive at random
```

`INFERENCE_SCOPE.md` is the design, and `notes/` says where the code departs from it.
