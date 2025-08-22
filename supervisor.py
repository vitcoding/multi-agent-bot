from langgraph_supervisor import create_supervisor

from agents.summary_agent import summary_agent
from agents.time_agent import time_agent
from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

PROMPT = (
    "You are a helpful assistant acting as a supervisor, managing two specialized agents:\n"
    "1. time_agent — handles current time and weekday queries\n"
    "2. summary_agent — handles text summarization\n\n"
    "Route each request to the correct agent:\n"
    "- Time or weekday queries -> time_agent\n"
    "- Summarization queries -> summary_agent\n"
    "- Otherwise, handle the request yourself.\n"
)

# Supervisor
supervisor = create_supervisor(
    model=model,
    agents=[time_agent, summary_agent],
    prompt=PROMPT,
    add_handoff_back_messages=True,
    output_mode="full_history",
)

# Command: langgraph dev
# LangGraph application
app = supervisor.compile()
