"""Equal target sets, contiguous lanes, no interleaving unrelated documents."""
from dataclasses import dataclass

BUDGET = 500_000_000
GLOBAL = 65_536
STEPS = (BUDGET + GLOBAL - 1) // GLOBAL
SMOKE = 200


@dataclass(frozen=True)
class ContiguousChunkStream:
    recurrent: bool
    smoke: bool = False
    chunk_width: int = 256

    @property
    def lanes(self):
        return 64 if self.recurrent else 8

    @property
    def budget(self):
        return GLOBAL * SMOKE if self.smoke else BUDGET

    @property
    def base(self):
        return BUDGET if self.smoke else 0

    def spans(self, step):
        """Return half-open target spans; predecessor is context, never rescored."""
        if step < 0 or step * GLOBAL >= self.budget:
            raise IndexError(step)
        lane_len = self.budget // self.lanes
        start = step * (GLOBAL // self.lanes)
        stop = min(start + GLOBAL // self.lanes, lane_len)
        for lane in range(self.lanes):
            origin = self.base + lane * lane_len
            yield origin + start, origin + stop

    def chunks(self, data, step):
        import torch
        width = GLOBAL // self.lanes
        y = torch.full((self.lanes, width), -100, device=data.device, dtype=torch.long)
        x = torch.zeros_like(y)
        # data has one leading EOS; copy one rectangle, even for the partial update.
        rows = data.as_strided((self.lanes, self.budget // self.lanes + 1),
                               (self.budget // self.lanes, 1), self.base)
        offset = step * width
        n = min(width, self.budget // self.lanes - offset)
        if not 0 < n <= width or step < 0:
            raise IndexError(step)
        x[:, :n] = rows[:, offset:offset+n]
        y[:, :n] = rows[:, offset+1:offset+n+1]
        chunk = self.chunk_width if self.recurrent else width
        for i in range(0, n, chunk):
            stop = min(i+chunk, n)
            yield x[:, i:stop].contiguous(), y[:, i:stop].contiguous(), (stop-i)*self.lanes


if __name__ == '__main__':
    for recurrent in (True, False):
        for smoke in (True, False):
            s = ContiguousChunkStream(recurrent, smoke)
            cursor = [a for a, _ in s.spans(0)]
            for step in range(SMOKE if smoke else STEPS):
                spans = list(s.spans(step))
                assert cursor == [a for a, _ in spans]
                assert sum(b-a for a,b in spans) == min(GLOBAL, s.budget - step*GLOBAL)
                cursor = [b for _,b in spans]
            assert cursor == [a for a,_ in s.spans(0)][1:] + [s.base+s.budget]
            print('PASS', s, step+1, cursor[-1]-s.base)
