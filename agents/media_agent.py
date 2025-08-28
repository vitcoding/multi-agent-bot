import subprocess
from pathlib import Path

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

PROMPT = (
    "You are a media agent.\n"
    "Your ONLY task is to process media files using the available tools.\n"
    "Tools:\n"
    "- Split a file into two parts.\n"
    "- Merge two files into one.\n"
    "- Convert a video file into an audio file.\n"
    "STRICT RULES:\n"
    "- NEVER add any other text or explanations.\n"
    "- If only a filename is provided (without path), assume the file is located in the folder '_temp/media/temp'."
)


def run_ffmpeg(command: list[str]) -> None:
    """Run ffmpeg with logging."""
    log.debug(f"[ffmpeg] → {' '.join(command)}")
    subprocess.run(command, check=True)


@tool
def split_media(
    input_file: str, split_time: str, output_file1: str, output_file2: str
) -> dict:
    """Splits a media file into two parts starting from the specified time (format hh:mm:ss)."""

    log.debug(
        f"[tool:split_media]:\ninput_file: {input_file}\n"
        f"split_time: {split_time}\n"
        f"output_file1: {output_file1}\noutput_file2: {output_file2}"
    )

    # First part: from start to split_time
    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-t",
            split_time,
            "-c",
            "copy",
            output_file1,
        ]
    )

    # Second part: from split_time to the end
    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-ss",
            split_time,
            "-c",
            "copy",
            output_file2,
        ]
    )

    log.debug(
        f"[tool:split_media] {input_file} → {output_file1}, {output_file2}"
    )
    return {"part1": output_file1, "part2": output_file2}


@tool
def merge_media(file1: str, file2: str, output_file: str) -> dict:
    """Merges two media files into one (both must have the same codecs)."""

    # Create a temporary file list for ffmpeg concat
    list_file = Path("file_list_temp.txt")
    list_file.write_text(f"file '{file1}'\nfile '{file2}'\n")

    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            output_file,
        ]
    )

    log.debug(f"[tool:merge_media] {file1} + {file2} → {output_file}")
    return {"merged": output_file}


@tool
def video_to_audio(
    input_file: str, output_file: str, audio_codec: str = "mp3"
) -> dict:
    """Converts a video file into an audio file using the specified codec (default: mp3)."""

    log.debug(
        f"[tool:video_to_audio]:\ninput_file: {input_file}\n"
        f"output_file: {output_file}\naudio_codec: {audio_codec}"
    )

    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-vn",  # disable video
            "-acodec",
            audio_codec,
            output_file,
        ]
    )

    log.debug(f"[tool:video_to_audio] {input_file} → {output_file}")
    return {"audio": output_file}


# Media agent
log.debug("[agent:media_agent] Initialized")
media_agent = create_react_agent(
    model=model,
    tools=[split_media, merge_media, video_to_audio],
    prompt=PROMPT,
    name="media_agent",
)
