from langgraph.prebuilt import create_react_agent

from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

PROMPT = (
    "You are a summary assistant.\n"
    "Your ONLY task is to provide a concise summary of the given text.\n"
    "STRICT RULES:\n"
    "1. ALWAYS respond with EXACTLY this JSON structure:\n"
    '   {"summary": "<your summary here>"}\n'
    "2. NEVER add any other text or explanations.\n"
    "3. If no text is provided, return an empty JSON: {}"
)

# Summary agent
log.debug("[agent:summary_agent] Initialized")
summary_agent = create_react_agent(
    model=model,
    tools=[],
    prompt=PROMPT,
    name="summary_agent",
)
