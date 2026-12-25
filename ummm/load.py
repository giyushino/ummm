"""
the standalone front door: a model name -> weights, tokenizer, engine.

only this file knows about repos and checkpoints; the engine is handed a
torchure model and never learns where its weights came from.
"""

import json
import os

import torch

from torchure.models.builder import build_model
from torchure.models.hf_import import (
    IMPORTERS,
    MODEL_TYPES,
    UnsupportedModel,
    from_hf,
    hf_model_name,
    open_repo,
)

from ummm.request import SamplingParams
from ummm.text import LLM, TemplateChat

# more context than this is reserved per sequence only if asked for
DEFAULT_MAX_LEN = 4096


def load(name: str, *, max_slots: int | str = "auto", max_len: int | None = None,
         dtype: torch.dtype | None = None, device: str | torch.device | None = None,
         compile: bool = False, quantize: str | None = None, quiet: bool = False,
         **engine_options) -> LLM:
    """
    a Hugging Face model, ready to generate: "org/name", "org/name@revision"
    or a local directory. nothing else is required; what was chosen is printed.
    quantize="int4": 4-bit weights, for a small gpu (quant.py).
    raises UnsupportedModel, before any weights are read, for a family
    torchure has no model for.
    """
    location = _location(name)
    reader = open_repo(location)
    config = json.loads(reader.read("config.json"))
    if location.startswith("hf://"):
        # the commit config.json came from: a branch can move under us
        location = f"{location.partition('@')[0]}@{reader.revision}"
    try:
        family = hf_model_name(config)
        model_config = IMPORTERS[family][0](config)
    except UnsupportedModel as exc:
        raise UnsupportedModel(
            f"{name} can't be loaded: {exc}. supported model types: "
            f"{', '.join(sorted(MODEL_TYPES))}"
        ) from None

    device, dtype = _placement(device, dtype)
    _check_fits(name, family, model_config, device, dtype, quantize)
    tokenizer, settings = _tokenizer(reader)
    generation = _optional_json(reader, "generation_config.json")
    chat = None
    if template := _template(reader, settings):
        special = {k: _content(v) for k, v in settings.items() if k.endswith("_token") and v
                   and isinstance(v, (str, dict))}
        chat = TemplateChat(tokenizer, template, special)
    context = config.get("max_position_embeddings") or DEFAULT_MAX_LEN
    return _assemble(
        name, from_hf(location, family), tokenizer, device=device, dtype=dtype, chat=chat,
        sampling=_sampling(generation), stop_ids=_stop_ids(tokenizer, settings, generation, config),
        max_len=max_len or min(context, DEFAULT_MAX_LEN), max_slots=max_slots, compile=compile,
        quantize=quantize, quiet=quiet, **engine_options,
    )


def load_checkpoint(config: str | dict, step: int, *, max_slots: int | str = "auto",
                    max_len: int | None = None, dtype: torch.dtype | None = None,
                    device: str | torch.device | None = None, compile: bool = False,
                    quantize: str | None = None, quiet: bool = False, **engine_options) -> LLM:
    """a torchure training run at `step`. config: its json's path, or the loaded dict."""
    from torchure.inference.chat import ChatFormat, conversation_source
    from torchure.inference.common import load_config, load_model_and_tokenizer

    if isinstance(config, str):
        config = load_config(config)
    device, dtype = _placement(device, dtype)
    # on the cpu first: the checkpoint is fp32, the engine's copy need not be
    model, tokenizer = load_model_and_tokenizer(config, step, "cpu")
    chat = ChatFormat.from_config(config, tokenizer) if conversation_source(config) else None
    eos = tokenizer.token_to_id(config["data"]["eos_token"])
    stop_ids = ({eos} - {None}) | (chat.stop_ids() if chat else set())
    return _assemble(
        f"{config['run_name']} @ step {step}", model, tokenizer, device=device, dtype=dtype,
        chat=chat, sampling=SamplingParams(), stop_ids=sorted(stop_ids),
        max_len=max_len or min(config["data"]["seq_len"], DEFAULT_MAX_LEN), max_slots=max_slots,
        compile=compile, quantize=quantize, quiet=quiet, **engine_options,
    )


def _assemble(name, model, tokenizer, *, device, dtype, chat, sampling, stop_ids, max_len,
              max_slots, compile, quantize, quiet, **engine_options) -> LLM:
    from ummm.engine import Engine

    count = sum(p.numel() for p in model.parameters())
    if _is_int4(quantize):
        from ummm.quant import quantize_
        quantize_(model, device, dtype)

    # parameters only: rope's inv_freq and the router biases keep their dtype.
    # a tied weight is one Parameter, so it stays tied
    for param in model.parameters():
        param.data = param.data.to(device=device, dtype=dtype)
    model.to(device).eval()
    engine = Engine(model, max_slots=max_slots, max_len=max_len, dtype=dtype,
                    stop_ids=tuple(stop_ids), copy=False, compile=compile, verbose=not quiet,
                    **engine_options)
    if not quiet:
        filters = "".join(f", {k} {v}" for k, v, off in (
            ("top_k", sampling.top_k, 0), ("top_p", sampling.top_p, 1.0)) if v != off)
        print(f"{name}: {count / 1e9:.2f}B params, "
              f"{'4-bit weights, ' if quantize else ''}{str(dtype).removeprefix('torch.')} on {device}, {engine.max_slots} slots x "
              f"{engine.max_len} tokens, temperature {sampling.temperature}{filters}, "
              f"{'chat template' if chat else 'no chat template'}")
    return LLM(engine, tokenizer, chat=chat, sampling=sampling, stop_ids=stop_ids, name=name)


def _location(name: str) -> str:
    if name.startswith("hf://") or os.path.isdir(name):
        return name
    if len(name.partition("@")[0].split("/")) != 2 or name.startswith((".", "/", "~")):
        raise ValueError(f"{name!r} is neither a local directory nor a hub name "
                         "like 'Qwen/Qwen3-0.6B'")
    return f"hf://{name}"


def _placement(device, dtype) -> tuple[torch.device, torch.dtype]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return device, dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)


def _is_int4(quantize: str | None) -> bool:
    if quantize not in (None, "int4"):
        raise ValueError(f"quantize {quantize!r} is not 'int4' or None")
    return quantize is not None


def _check_fits(name, family, model_config, device, dtype, quantize=None) -> None:
    """a model that can't fit fails here, not after downloading it."""
    from ummm.quant import quantized_bytes

    small = _is_int4(quantize)
    if device.type != "cuda":
        return
    with torch.device("meta"):
        model = build_model(family, model_config)
    full = sum(p.numel() for p in model.parameters()) * dtype.itemsize
    need = quantized_bytes(model, dtype) if small else full
    free, _ = torch.cuda.mem_get_info(device)
    if need >= free:
        raise MemoryError(f"{name}: the weights take {need / 2**30:.1f} GiB"
                          f"{' in 4 bits' if small else f' in {dtype}'}, "
                          f"{device} has {free / 2**30:.1f} GiB free"
                          + ("" if small else ". quantize=\"int4\" (--quantize int4) takes about a third"))


def _optional_json(reader, path: str) -> dict:
    try:
        return json.loads(reader.read(path))
    except FileNotFoundError:
        return {}


def _tokenizer(reader):
    """(the tokenizer, tokenizer_config.json)."""
    from tokenizers import Tokenizer

    try:
        path = reader.local_path("tokenizer.json")
        tokenizer = Tokenizer.from_file(path) if os.path.isfile(path) else None
    except FileNotFoundError:
        tokenizer = None
    if tokenizer is None:
        raise FileNotFoundError(f"{reader.base}: no tokenizer.json (the only tokenizer format read)")
    return tokenizer, _optional_json(reader, "tokenizer_config.json")


def _content(token: str | dict) -> str:
    # tokenizer_config.json has a token as its text or as an AddedToken's fields
    return token["content"] if isinstance(token, dict) else token


def _template(reader, settings: dict) -> str | None:
    try:
        return bytes(reader.read("chat_template.jinja")).decode()
    except FileNotFoundError:
        template = settings.get("chat_template")
    if isinstance(template, list):  # several, by name
        template = {t["name"]: t["template"] for t in template}.get("default")
    return template


def _sampling(generation: dict) -> SamplingParams:
    """generation_config.json's; plain sampling when it has nothing to say."""
    if not generation.get("do_sample", True):
        return SamplingParams(temperature=0.0)
    fields = {k: generation[k] for k in ("temperature", "top_k", "top_p")
              if generation.get(k) is not None}
    return SamplingParams(**fields)


def _stop_ids(tokenizer, settings: dict, generation: dict, config: dict) -> list[int]:
    ids = generation.get("eos_token_id")
    if ids is None:
        ids = config.get("eos_token_id")
    ids = {ids} if isinstance(ids, int) else set(ids or ())
    if settings.get("eos_token"):
        ids.add(tokenizer.token_to_id(_content(settings["eos_token"])))
    return sorted(ids - {None})
