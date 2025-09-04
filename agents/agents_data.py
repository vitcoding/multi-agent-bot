AGENTS_DATA = (
    "time_agent — handles current time and weekday queries",
    "summary_agent — handles text summarization queries",
    "media_agent — handles media file processing (split, merge, video to audio)",
)


AGENTS_ROUTES = (
    "Time or weekday queries -> time_agent",
    "Summarization queries -> summary_agent",
    "Media processing queries (split, merge, video to audio, get file metadata) -> media_agent",
    "Otherwise, handle the request yourself",
)


def get_agents_data(
    data: list | tuple[str] = AGENTS_DATA, in_text: bool = True
) -> list[str] | str:
    i = 0
    output_data = []
    for line in data:
        i += 1
        output_data.append(f"  {i}. {line}")

    if in_text:
        return "\n".join(output_data)

    return output_data


def get_agents_routes(
    data: list | tuple[str] = AGENTS_ROUTES, in_text: bool = True
) -> list[str] | str:
    output_data = []
    for line in data:
        output_data.append(f"  - {line}")

    if in_text:
        return "\n".join(output_data)

    return output_data
