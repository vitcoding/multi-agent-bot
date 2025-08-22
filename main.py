import asyncio

from langchain_core.messages.ai import AIMessage

from core.logger import configure_logger
from supervisor import app
from tools.logs import get_log_separator

log = configure_logger(__name__, log_to_file=True)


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
