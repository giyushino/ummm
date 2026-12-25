"""who holds which page of a paged cache (slots.PagedStore has the pages themselves)."""


class Pages:
    """samples of a prompt share its full pages, so a page can have several holders."""

    def __init__(self, count: int):
        self.count = count
        self.free = list(range(count - 1, 0, -1))      # page 0 is nobody's
        self.holders = [0] * count

    @property
    def used(self) -> int:
        return self.count - 1 - len(self.free)

    def take(self, n: int) -> list[int]:
        return self.share([self.free.pop() for _ in range(n)])

    def share(self, pages: list[int]) -> list[int]:
        for p in pages:
            self.holders[p] += 1
        return pages

    def drop(self, pages: list[int]) -> None:
        for p in pages:
            self.holders[p] -= 1
            if not self.holders[p]:
                self.free.append(p)
