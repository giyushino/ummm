# ummm

yet again a new inference engine!

Samples from any causal LM that [torchure](https://github.com/giyushino/torchure)
can train, by running the training module itself. There is no second copy of the
architecture to keep in step, so a new model can be sampled as soon as it can
decode, and the logprobs you train on come from the model you train.

It is built for rollouts: many samples per prompt, offline batches, weights that
change every step. It is not a server.

| works today | how it was checked |
|---|---|
| Qwen3, Llama 3 (with 3.1-style scaled RoPE), OLMo 3, looped Qwen3, Kimi K3.1, Inkling2 mini | same tokens as an uncached reference decoder, fp32 on CPU |
| compiled FlexAttention steps in recorded CUDA graphs | the same, on an H100 in fp32; bf16 drift is at the level of the trainer's own rounding |
| throughput | Qwen3-0.6B on one H100 NVL: 21,300 tok/s on a GRPO-shaped batch, vLLM 0.35.0 23,600 (`notes/LOG.md`) |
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
```

```
ummm chat --model Qwen/Qwen3-0.6B
ummm generate --model Qwen/Qwen3-0.6B --prompts prompts.jsonl --out out.jsonl --compile
ummm generate --config run.json --step 5000 "Once upon a time"     # a torchure checkpoint
```

Settings come from the model's repo, and the number of parallel sequences from
free memory.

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

`examples/grpo.py` is a complete loop. Things worth knowing:

- **`logprobs` is the unfiltered `log_softmax(logits / temperature)`.** With top-k
  or top-p that is not the probability a token was drawn with, so RL should check
  `SamplingParams.is_exact`.
- **Match the trainer's dtype.** FSDP computes in pure bf16, which is the default
  here. DDP and one-GPU training use fp32 weights under autocast: pass
  `autocast=True`. `ummm.drift` measures what is left.
- **The engine keeps its own copy of the weights**, so training can go on while
  the model's modules carry hooks and compiled forwards.
- **`max_new_tokens` can be a list**, one limit per sample; the prompt is still
  computed once.
- **A sample depends only on (seed, sample index, position)**, not on what else is
  in the batch, up to rounding in the logits.
- **`paged=True` fits more sequences** by giving them cache memory as they grow. Use it when
  most rollouts end well before `max_new_tokens`: +31% on a GRPO-shaped batch for OLMo 3 7B.
- `compile=True` spends its time in the first `generate`, or in `engine.warmup()`.
- With FSDP, every rank builds an engine and samples its own prompts, and
  `refresh_weights(fsdp)` is collective.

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
```

`INFERENCE_SCOPE.md` is the design, and `notes/` says where the code departs from it.
