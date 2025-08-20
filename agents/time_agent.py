from datetime import datetime, timezone

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

PROMPT = (
    "You are a time agent.\n"
    "Your ONLY task is to return the current time using the `get_current_time` tool, "
    "or the current weekday using the `get_current_weekday` tool.\n"
    "STRICT RULES:\n"
    "- NEVER add any other text or explanations."
)


@tool
def get_current_time() -> dict:
    """Return current UTC time in ISO-8601 format."""
    time_utc = datetime.now(timezone.utc)
    time_utc_formatted = time_utc.isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )
    log.debug(f"[tool:get_current_time] → {time_utc_formatted}")
    return {"utc": time_utc_formatted}


@tool
def get_current_weekday() -> dict:
    """Return the current weekday name in English."""

    weekday_name = datetime.now(timezone.utc).strftime("%A")
    log.debug(f"[tool:get_current_weekday] → {weekday_name}")
    return {"weekday": weekday_name}


# Time agent
log.debug("[agent:time_agent] Initialized")
time_agent = create_react_agent(
    model=model,
    tools=[get_current_time, get_current_weekday],
    prompt=PROMPT,
    name="time_agent",
)
