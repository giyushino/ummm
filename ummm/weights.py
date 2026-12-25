"""
the engine's own copy of the model, and how to refresh it.

the trainer's module can't be sampled from directly: it carries fsdp / tp hooks
and compiled forwards, and its parameters move between a shard and a gathered
buffer. so the engine keeps a second instance of the same classes, in the
trainer's compute dtype, and copies weights into it between steps. the copy's
tensors never move, so compiled code and recorded cuda graphs stay valid.
"""

import copy
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn


def inference_copy(model: nn.Module, dtype: torch.dtype, device: torch.device,
                   shape_of: Callable[[nn.Parameter], tuple[int, ...]] | None = None,
                   share: bool = False) -> nn.Module:
    """
    the same modules with new, UNINITIALIZED parameters: no hooks, no compiled
    or patched forwards. needs no config, so it works for any model class.
    parameters get `dtype`, buffers keep theirs (rope frequencies and router
    biases must not be rounded). a tied weight stays tied.

    share: parameters and buffers ARE the model's tensors, not new ones.
    """
    if share:
        for name, p in model.named_parameters():
            if p.device != device or (p.is_floating_point() and p.dtype != dtype):
                raise ValueError(
                    f"can't share {name}: it is {p.dtype} on {p.device}, the engine computes with "
                    f"{dtype} on {device}. fp32 weights trained under autocast need autocast=True")
    base = nn.Module().__dict__.keys()
    params: dict[int, nn.Parameter] = {}

    def new_param(p: nn.Parameter) -> nn.Parameter:
        if id(p) not in params and share:
            params[id(p)] = nn.Parameter(p.detach(), requires_grad=False)
        elif id(p) not in params:
            shape = tuple(p.shape) if shape_of is None else shape_of(p)
            kind = dtype if p.is_floating_point() else p.dtype
            params[id(p)] = nn.Parameter(torch.empty(shape, dtype=kind, device=device),
                                         requires_grad=False)
        return params[id(p)]

    modules: dict[int, nn.Module] = {}

    def clone(old: nn.Module) -> nn.Module:
        if id(old) in modules:
            return modules[id(old)]
        if getattr(old, "remote", None) is not None:
            raise ValueError("expert-parallel weights are not supported: each rank holds a slice")
        cls = type(old)
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        modules[id(old)] = new
        for name, value in old.__dict__.items():
            # (an instance attribute that hides a method is a patch: a compiled
            # forward, or an attention method replaced by a parallel one)
            if name in base or (callable(value) and callable(getattr(cls, name, None))):
                continue
            new.__dict__[name] = copy.copy(value) if isinstance(value, dict | list | set) else value
        for name, p in old._parameters.items():
            new._parameters[name] = None if p is None else new_param(p)
        for name, b in old._buffers.items():
            new._buffers[name] = None if b is None else (
                b.detach() if share else b.detach().to(device, copy=True))
        new._non_persistent_buffers_set = set(old._non_persistent_buffers_set)
        for name, m in old._modules.items():
            new._modules[name] = None if m is None else clone(m)
        new.training = False
        return new

    out = clone(model)
    if share:
        return out      # (same device, so nothing cached is stale)
    for new, old in zip(out.modules(), model.modules(), strict=True):
        if hasattr(new, "init_buffers"):
            new.init_buffers()      # drops cached tensors that live on the old device
            for name, b in old._buffers.items():
                if b is not None:
                    new._buffers[name].copy_(b)
    return out


def realias(target: nn.Module, source: nn.Module) -> bool:
    """
    point a shared copy at the source's tensors again, where the source has
    replaced one instead of writing into it. returns whether any had moved:
    recorded cuda graphs still read the old address then.
    """
    moved = False
    for named in ("named_parameters", "named_buffers"):
        old = dict(getattr(source, named)())
        for name, mine in getattr(target, named)():
            theirs = old[name]
            if mine.data_ptr() == theirs.data_ptr():
                continue
            if (mine.shape, mine.dtype, mine.device) != (theirs.shape, theirs.dtype, theirs.device):
                raise ValueError(f"{name} was {tuple(mine.shape)} {mine.dtype} on {mine.device} when "
                                 f"the engine was made and is {tuple(theirs.shape)} {theirs.dtype} on "
                                 f"{theirs.device} now: make a new engine")
            mine.data = theirs.detach()
            moved = True
    return moved


def _named(source) -> tuple[Iterable[tuple[str, torch.Tensor]], nn.Module | None]:
    """(the parameters of a source, the module whose buffers go with them)."""
    if isinstance(source, nn.Module):
        return source.named_parameters(), source
    if isinstance(source, dict):
        return source.items(), None
    return source, None


@torch.no_grad()
def refresh(target: nn.Module, source, dtype: torch.dtype) -> None:
    """
    copy a source's weights into `target` in place:

      nn.Module             live parameters (one gpu, or ddp) and buffers
      torchure FSDP / HSDP  gathered one unit at a time. collective: every
                            rank must call it, between steps
      dict or iterable      (name, tensor), a state_dict for example

    every parameter must be covered; a partial refresh would sample from a
    policy that never existed.
    """
    if hasattr(source, "full_params"):
        named, holder = source.full_params(dtype), source.model
    else:
        named, holder = _named(source)
    params = dict(target.named_parameters())
    buffers = dict(target.named_buffers())
    # a state_dict lists a tied weight under each of its names
    alias = {name: p for name, p in target.named_parameters(remove_duplicate=False)}
    missing = {id(p): name for name, p in params.items()}
    for name, tensor in named:
        name = name.replace("_orig_mod.", "")
        if name in alias:
            p = alias[name]
            if p.shape != tensor.shape:
                raise ValueError(
                    f"{name}: the source has {tuple(tensor.shape)}, the model {tuple(p.shape)}. "
                    "a model sharded by fsdp is refreshed from its FSDP object, not the module"
                )
            p.copy_(tensor)
            missing.pop(id(p), None)
        elif name in buffers:
            buffers[name].copy_(tensor)
        else:
            raise ValueError(f"the source has {name!r}, which the model does not")
    if missing:
        raise ValueError(f"the source has no weights for {sorted(missing.values())[:5]} "
                         f"({len(missing)} parameters)")
    if holder is not None:
        # router biases change every optimizer step and decide the routing:
        # they are weights in all but name
        for name, b in holder.named_buffers():
            buffers[name.replace("_orig_mod.", "")].copy_(b)
