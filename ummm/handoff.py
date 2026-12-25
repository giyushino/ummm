"""a computed prompt on its way from one engine to another."""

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

    @property
    def bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def move_async(
        self,
        device: torch.device | str,
        wait_event: torch.cuda.Event | None = None,
    ) -> tuple["Handoff", torch.cuda.Event | None]:
        """
        non-blocking copy to `device` on a dedicated copy stream. packs
        equal-shaped kv tensors in bounded chunks (~130 MB max temp buffer) so
        paged decode GPUs with tight free VRAM do not OOM.
        """
        device = torch.device(device)
        source = self.logits.device
        if source == device:
            return self, wait_event
        if source.type != "cuda" or device.type != "cuda":
            if wait_event is not None:
                wait_event.synchronize()
            moved = [t.to(device) for t in self.tensors]
            return replace(self, state=moved[:-1], logits=moved[-1]), None

        stream = _copy_stream(source)
        if wait_event is not None:
            stream.wait_event(wait_event)
        with torch.cuda.device(source), torch.cuda.stream(stream):
            if self.state and len({(t.shape, t.dtype) for t in self.state}) == 1:
                moved_state: list[torch.Tensor] = []
                for start in range(0, len(self.state), _PACK_CHUNK):
                    chunk = self.state[start : start + _PACK_CHUNK]
                    stacked = torch.stack(chunk)
                    moved_state.extend(stacked.to(device, non_blocking=True).unbind(0))
                    stacked.record_stream(stream)
            else:
                moved_state = [t.to(device, non_blocking=True) for t in self.state]
                for t in self.state:
                    t.record_stream(stream)
            moved_logits = self.logits.to(device, non_blocking=True)
            self.logits.record_stream(stream)
            done = torch.cuda.Event()
            done.record(stream)
        return replace(self, state=moved_state, logits=moved_logits), done

    def to(
        self,
        device: torch.device | str,
        wait_event: torch.cuda.Event | None = None,
    ) -> "Handoff":
        """a copy on `device`, synchronized with `device`'s current stream."""
        moved, done = self.move_async(device, wait_event=wait_event)
        if done is not None:
            dev = torch.device(device)
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.current_stream(dev).wait_event(done)
        return moved


_streams: dict[torch.device, torch.cuda.Stream] = {}


def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    if device not in _streams:
        with torch.cuda.device(device):
            _streams[device] = torch.cuda.Stream(device)
    return _streams[device]
