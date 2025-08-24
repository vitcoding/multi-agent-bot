import asyncio
from collections import deque

from langchain_core.messages.ai import AIMessage

from core.config import settings
from core.logger import configure_logger
from supervisor import app
from tools.logs import get_log_separator
from tools.tokens import count_tokens

log = configure_logger(__name__, log_to_file=True)

HISTORY_SIZE = 20


async def main(stream: bool = False):
    """Run user interaction loop."""

    main_sep = f" {main.__name__} launched (stream={stream}) "
    log.info(get_log_separator(name=main_sep, sep="="))

    chat_history = deque(maxlen=HISTORY_SIZE)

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
                {"messages": list(chat_history)},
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
                {"messages": list(chat_history)},
            )
            last_message: AIMessage = response["messages"][-1]
            log.debug(f"last_message: \n{last_message}")

            assistant_response = last_message.content

        log.info(f"assistant_response: {assistant_response}")

        chat_history.append(
            {"role": "assistant", "content": assistant_response}
        )
        log.info(f"History length: {len(chat_history)}/{HISTORY_SIZE}")

        # tokens counter
        if settings.ai.provider == "openai":
            history_list = list(chat_history)
            tokens_used = count_tokens(history_list)
            log.info(f"Tokens used: {tokens_used}")

        # for debug
        # log.debug(f"chat_history: \n{chat_history}")
        print(f"Assistant: \n{assistant_response}")
        log.debug(f"{get_log_separator()}\n\n")


# Command: python main.py
# Entry point
if __name__ == "__main__":
    # asyncio.run(main())
    asyncio.run(main(stream=True))
