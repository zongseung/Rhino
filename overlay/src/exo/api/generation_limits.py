"""Per-request limits for local text generation."""

from collections import deque


class RepetitionGuard:
    """Measure how many tokens the tail has repeated a block of 1 to max_period tokens."""

    # ponytail: one fixed limit, so a literal list of 86 zeros (3 tokens each) still stops.
    # Raise it if long constant data is a normal answer.
    limit = 256
    max_period = 16

    def __init__(self) -> None:
        self.tail: deque[int] = deque(maxlen=self.max_period)
        self.runs = list(range(self.max_period + 1))

    def push(self, token_id: int) -> int:
        for period, previous in enumerate(self.tail, 1):
            self.runs[period] = self.runs[period] + 1 if previous == token_id else period
        self.tail.appendleft(token_id)
        return next((period for period, run in enumerate(self.runs) if run >= self.limit), 0)
