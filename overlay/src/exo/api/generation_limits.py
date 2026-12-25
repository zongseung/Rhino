"""Per-request limits for local text generation."""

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
    """Match consecutive token blocks at the tail as in vLLM check_sequence_repetition."""

    repeats = 8
    max_period = 16

    def __init__(self) -> None:
        self.tokens: list[int] = []

    def push(self, token_id: int) -> int:
        tokens = self.tokens
        tokens.append(token_id)
        if len(tokens) > self.max_period * self.repeats:
            tokens.pop(0)
        for period in range(1, len(tokens) // self.repeats + 1):
            if tokens[-period - 1] != token_id:
                continue
            if tokens[-period * self.repeats:] == tokens[-period:] * self.repeats:
                return period
        return 0
