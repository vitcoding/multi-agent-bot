import asyncio

from langchain_core.messages.ai import AIMessage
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


def get_log_separator(
    name: str = None,
    sep: str = "-",
    start_sep_count: int = 5,
    end_sep_count: int = 25,
) -> str:
    start_sep = sep * start_sep_count
    end_sep = sep * end_sep_count
    separator_line = f"{start_sep}{name if name else ''}{end_sep}"
    return separator_line


async def main(stream: bool = False):
    """Run user interaction loop."""

    main_sep = f" {main.__name__} launched (stream={stream}) "
    log.info(get_log_separator(name=main_sep, sep="="))

    chat_history = []

    while True:
        log.debug(get_log_separator(name=" the dialogue cycle "))
        user_input = input("User:\n")
        log.info(f"user_input: {user_input}")

        if user_input.strip().lower() in {"exit", "quit", "q"}:
            print("Exiting...")
            break

        chat_history.append({"role": "user", "content": user_input})

        if stream:
            async for chunk in app.astream(
                {"messages": chat_history},
            ):
                for node, data in chunk.items():
                    messages = data.get("messages", [])
                    if messages:
                        last_message: AIMessage = messages[-1]
                        log.debug(f"last_message: \n{last_message}")

                        content = last_message.content
                        log.debug(f"content: {content}")

                # for debug
                # log.debug(f"chunk: \n{chunk}")
            assistant_response = content

        else:
            response = await app.ainvoke(
                {"messages": chat_history},
            )
            last_message: AIMessage = response["messages"][-1]
            log.debug(f"last_message: \n{last_message}")

            assistant_response = last_message.content

        log.info(f"assistant_response: {assistant_response}")

        chat_history.append(
            {"role": "assistant", "content": assistant_response}
        )
        # for debug
        # log.debug(f"chat_history: \n{chat_history}")
        print(f"Assistant: \n{assistant_response}")
        log.debug(f"{get_log_separator()}\n\n")


# Command: python supervisor.py
# Entry point
if __name__ == "__main__":
    # asyncio.run(main())
    asyncio.run(main(stream=True))
