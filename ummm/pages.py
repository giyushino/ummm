"""
who holds which page of a paged cache (slots.PagedStore has the pages themselves),
and, for a prefix cache, which tokens the pages nobody holds any more are about.
"""

import hashlib
from array import array
from collections import OrderedDict
from collections.abc import Sequence


def page_keys(tokens: Sequence[int], size: int) -> list[bytes]:
    """
    a name for each full page of `tokens`, of everything up to its end: the keys
    and values of a token depend on all tokens before it. a real hash, because on a
    server two users' prompts must never be taken for each other.
    """
    keys, last = [], b""
    for at in range(0, len(tokens) - size + 1, size):
        page = array("q", (int(t) for t in tokens[at : at + size]))
        last = hashlib.blake2b(last + page.tobytes(), digest_size=16).digest()
        keys.append(last)
    return keys


class Pages:
    """
    samples of a prompt share its full pages, so a page can have several holders. one
    that `remember` gave a name keeps its contents when the last holder drops it,
    until the memory is needed: the longest unused goes first.
    """

    def __init__(self, count: int):
        self.count = count
        # free: nothing worth keeping. page 0 is nobody's. (the longest free is taken
        # first, which gives `remember` time to name a page that was just dropped)
        self.free: OrderedDict[int, None] = OrderedDict.fromkeys(range(1, count))
        self.idle: OrderedDict[int, None] = OrderedDict()   # named, and without holders
        self.holders = [0] * count
        self.taken = [0] * count        # how often: whether it is still the same page
        self.named: dict[bytes, int] = {}
        self.name: dict[int, bytes] = {}

    @property
    def available(self) -> int:
        return len(self.free) + len(self.idle)

    @property
    def used(self) -> int:
        return self.count - 1 - self.available

    def take(self, n: int) -> list[int]:
        out = []
        for _ in range(n):
            if self.free:
                p, _ = self.free.popitem(last=False)
            else:
                p, _ = self.idle.popitem(last=False)
                del self.named[self.name.pop(p)]
            self.taken[p] += 1
            out.append(p)
        return self.share(out)

    def share(self, pages: list[int]) -> list[int]:
        for p in pages:
            self.idle.pop(p, None)
            self.holders[p] += 1
        return pages

    def drop(self, pages: list[int]) -> None:
        # (the last page first: without the ones before it, it can't be found)
        for p in reversed(pages):
            self.holders[p] -= 1
            if not self.holders[p]:
                (self.idle if p in self.name else self.free)[p] = None

    # the prefix cache

    def find(self, keys: list[bytes]) -> list[int]:
        """the pages of the longest known prefix, held by the caller from now on."""
        found = []
        for key in keys:
            if (p := self.named.get(key)) is None:
                break
            found.append(p)
        return self.share(found)

    def remember(self, keys: list[bytes], pages: list[int], taken: list[int] | None = None) -> None:
        """
        pages[i] holds what keys[i] names. taken: self.taken of each when that was
        so, for pages that have been dropped and may be someone else's by now.
        """
        for i in reversed(range(min(len(keys), len(pages)))):
            key, p = keys[i], pages[i]
            if key in self.named or p in self.name or (taken and self.taken[p] != taken[i]):
                continue
            self.named[key], self.name[p] = p, key
            if p in self.free:
                del self.free[p]
                self.idle[p] = None

    def release(self) -> None:
        """nobody holds anything any more. what is remembered stays."""
        for p, holders in enumerate(self.holders):
            if holders:
                self.holders[p] = 1
                self.drop([p])

    def forget(self) -> None:
        """the contents are gone, or were computed with old weights."""
        self.free.update(self.idle)
        self.idle.clear()
        self.named.clear()
        self.name.clear()
