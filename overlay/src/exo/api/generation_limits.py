"""Per-request limits for local text generation."""

from collections import deque

from exo.shared.types.text_generation import TextGenerationTaskParams


SUMMARY_TOKENS = 2048


def limit_compaction(task: TextGenerationTaskParams) -> TextGenerationTaskParams:
    """Recognize the OpenCode checkpoint envelope, including its empty-summary retry."""
    messages = task.chat_template_messages
    if not messages or messages[-1].get("role") != "user":
        return task
    prompt = messages[-1].get("content")
    if not isinstance(prompt, str):
        return task
    if prompt.startswith("The previous response did not fill in the required summary template"):
        if len(messages) < 2 or messages[-2].get("role") != "user":
            return task
        prompt = messages[-2].get("content")
    if not isinstance(prompt, str) or not all(
        marker in prompt for marker in ("<template>", "## Objective", "## Next Move", "</template>")
    ):
        return task
    if task.max_output_tokens is not None and task.max_output_tokens <= SUMMARY_TOKENS:
        return task
    return task.model_copy(update={"max_output_tokens": SUMMARY_TOKENS})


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
