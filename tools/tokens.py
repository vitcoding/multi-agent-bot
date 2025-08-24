import tiktoken

from core.config import settings


def count_tokens(
    messages: list[dict[str, str]], model: str = settings.openai.model
) -> int:
    """Counts chat history tokens."""

    enc = tiktoken.encoding_for_model(model)
    total_tokens = 0
    for msg in messages:
        total_tokens += len(enc.encode(msg["content"]))
    return total_tokens
