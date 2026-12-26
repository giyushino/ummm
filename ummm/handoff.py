"""a computed prompt on its way from one engine to another."""

import threading
from dataclasses import dataclass, replace

import torch

from ummm.request import Request

_PACK_CHUNK = 8  # pack up to 8 equal-shaped tensors per peer DMA (~130 MB for 8B @ 8k)


@dataclass(frozen=True, eq=False)
class Handoff:
    """
    everything the samples of a request start from, whatever the layout of the
    engine that made it or takes it. plain tensors, so it can be moved with
    `to`, pickled, or sent. nothing is sampled yet: the engine that takes it
    draws the first token too.
    """
    request: Request
    # in the order of the model's decode plan; a kv tensor is (heads, tokens, dim)
    state: list[torch.Tensor]
    logits: torch.Tensor        # after the last prompt token
    weight_version: int

    @property
    def tensors(self) -> list[torch.Tensor]:
        return [*self.state, self.logits]

    def to(self, device: torch.device | str) -> "Handoff":
        """
        a copy on `device`, ready for whatever its current stream runs next. between
        two gpus nothing waits on the cpu: it runs on the source's copy stream, which
        must already wait for whatever computes these tensors.
        """
        device, source = torch.device(device), self.logits.device
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if source == device:
            return self
        if source.type != "cuda" or device.type != "cuda":
            moved = [t.to(device) for t in self.tensors]
            return replace(self, state=moved[:-1], logits=moved[-1])

        stream = _copy_stream(source)
        # the caller may drop these before the copy has run: their memory must not
        # go to the next prefill until it has
        for t in self.tensors:
            t.record_stream(stream)
        with torch.cuda.device(source), torch.cuda.stream(stream):
            if len({(t.shape, t.dtype) for t in self.state}) == 1:
                # packed, but in chunks: a paged decode gpu has little memory to spare
                state = []
                for start in range(0, len(self.state), _PACK_CHUNK):
                    packed = torch.stack(self.state[start : start + _PACK_CHUNK])
                    state.extend(packed.to(device, non_blocking=True).unbind(0))
            else:
                state = [t.to(device, non_blocking=True) for t in self.state]
            logits = self.logits.to(device, non_blocking=True)
            done = stream.record_event()
        torch.cuda.current_stream(device).wait_event(done)
        return replace(self, state=state, logits=logits)


_streams: dict[torch.device, torch.cuda.Stream] = {}
_streams_lock = threading.Lock()     # prefill and decode threads both ask


def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    with _streams_lock:
        if device not in _streams:
            _streams[device] = torch.cuda.Stream(device)
        return _streams[device]
