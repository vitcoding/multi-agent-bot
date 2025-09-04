from langgraph_supervisor import create_supervisor

from agents.agents_data import get_agents_data, get_agents_routes
from agents.media_agent import media_agent
from agents.summary_agent import summary_agent
from agents.time_agent import time_agent
from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

PROMPT = (
    "You are a helpful assistant acting as a supervisor, managing specialized agents:\n"
    f"{get_agents_data()}\n\n"
    "Route each request to the correct agent:\n"
    f"{get_agents_routes()}\n"
    "STRICT RULES:\n"
    "- If the request concerns information that needs to be obtained from "
    "a specialized agent, use only the information that you received from "
    "the specialized agent in the response, do not mention or rely on "
    "external knowledge"
)
log.debug(f"[supervisor:prompt]: \n{PROMPT}")

# Supervisor
supervisor = create_supervisor(
    model=model,
    agents=[
        time_agent,
        summary_agent,
        media_agent,
    ],
    prompt=PROMPT,
    add_handoff_back_messages=True,
    output_mode="full_history",
)

# Command: langgraph dev
# LangGraph application
app = supervisor.compile()
