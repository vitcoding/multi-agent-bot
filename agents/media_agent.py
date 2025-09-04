import json
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, TypedDict

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

DEFAULT_MEDIA_DIR = Path("_temp/media/temp")

PROMPT = (
    "You are a media agent.\n"
    "Your ONLY task is to process media files using the available tools.\n"
    "Tools:\n"
    "- Split a file into two parts.\n"
    "- Merge two files into one.\n"
    "- Convert a video file into an audio file.\n"
    "- Get metadata of a media file.\n"
    "STRICT RULES:\n"
    "- NEVER invent filenames for the user.\n"
    "- Always use filenames returned by the tools.\n"
    "- Do not add any extra explanations about filenames.\n"
    "- NEVER add any other text or explanations.\n"
    "- If only a filename is provided (without path), assume the file is located in the folder '_temp/media/temp'."
)


def run_ffmpeg(command: list[str]) -> None:
    """Run ffmpeg command with logging and error handling."""
    log.debug(f"[ffmpeg] → {' '.join(command)}")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        log.error(f"FFmpeg failed: {e.stderr}")
        raise


def resolve_path(file_path: str) -> Path:
    """
    Resolve the path for input or output file.
    - If absolute, return as Path.
    - If relative and already starts with DEFAULT_MEDIA_DIR, return as Path.
    - Otherwise, prepend DEFAULT_MEDIA_DIR.
    """
    p = Path(file_path)
    if p.is_absolute():
        return p
    if str(p).startswith(str(DEFAULT_MEDIA_DIR)):
        return p
    return DEFAULT_MEDIA_DIR / p


class Timestamp(TypedDict):
    start: int | str
    end: int | str | None


@tool
def split_media(
    input_file: str,
    timestamps: List[dict],
    output_files: Optional[List[str]] = None,
    audio_codec: Optional[str] = None,
    video_codec: Optional[str] = None,
) -> List[str] | str:
    """
    Split a media file (audio or video) into multiple parts.
    Automatically generates output filenames in format: original_from_to.ext.
    Always re-encodes to ensure audio/video integrity.

    Args:
        input_file (str): Path to the input media file.
        timestamps (List[dict]): List of {"start": int|str, "end": int|str|None}.
        output_files (Optional[List[str]]): List of output file paths. If None, names are generated automatically.
        audio_codec (Optional[str]): Audio codec to use (default: aac for video, libmp3lame for audio).
        video_codec (Optional[str]): Video codec to use (default: libx264).

    Returns:
        List[str] | str: List of created file paths or error message.
    """
    try:
        input_path = resolve_path(input_file)
        input_stem = input_path.stem
        input_ext = input_path.suffix.lower()

        # Convert any timestamp to HH:MM:SS format
        def to_hhmmss(t):
            if t is None:
                return None
            if isinstance(t, str):
                if ":" in t:
                    return t  # already HH:MM:SS
                t = int(t)  # numeric string
            h = t // 3600
            m = (t % 3600) // 60
            s = t % 60
            return f"{h:02d}:{m:02d}:{s:02d}"

        # Generate filenames with timings if not provided
        if output_files is None:
            output_files = []
            for ts in timestamps:
                start_str = to_hhmmss(ts["start"]).replace(":", "-")
                end_str = (
                    to_hhmmss(ts.get("end")).replace(":", "-")
                    if ts.get("end") is not None
                    else "end"
                )
                output_files.append(
                    f"{input_stem}_{start_str}_{end_str}{input_ext}"
                )

        if len(timestamps) != len(output_files):
            raise ValueError(
                "Number of timestamps and output files must match."
            )

        audio_exts = {".mp3", ".aac", ".m4a", ".ogg", ".opus"}
        video_exts = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"}

        for ts, output_file in zip(timestamps, output_files):
            start = ts["start"]
            end = ts.get("end")
            output_path = resolve_path(output_file)

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-ss",
                to_hhmmss(start),
            ]
            if end is not None:
                cmd += ["-to", to_hhmmss(end)]

            # Always re-encode for audio/video
            if input_ext in audio_exts:
                cmd += ["-c:a", audio_codec or "libmp3lame"]
            elif input_ext in video_exts:
                cmd += ["-c:v", video_codec or "libx264"]
                cmd += ["-c:a", audio_codec or "aac"]
            else:
                # Default to copy if unknown format
                cmd += ["-c", "copy"]

            cmd.append(str(output_path))
            run_ffmpeg(cmd)

        return [str(resolve_path(f)) for f in output_files]

    except Exception as e:
        log.error(f"Error while splitting media: {str(e)}", exc_info=True)
        return f"Error while splitting media: {str(e)}"


@tool
def merge_media(
    input_files: List[str],
    output_file: str,
    audio_codec: Optional[str] = None,
    video_codec: Optional[str] = None,
) -> str:
    """
    Merge multiple media files (audio or video) into one.
    Always re-encodes to ensure compatibility and preserve audio/video streams.
    Returns the path to the merged file.

    Args:
        input_files (List[str]): List of input media file paths.
        output_file (str): Path to the output media file.
        audio_codec (Optional[str]): Audio codec to use (default: aac for video, libmp3lame for audio).
        video_codec (Optional[str]): Video codec to use (default: libx264 for video).

    Returns:
        str: Path to the created merged file or error message.
    """
    try:
        input_paths = [resolve_path(f) for f in input_files]
        output_path = resolve_path(output_file)

        # Check that all input files exist
        for f in input_paths:
            if not f.exists():
                raise FileNotFoundError(f"Input file does not exist: {f}")

        audio_exts = {".mp3", ".aac", ".m4a", ".ogg", ".opus"}
        video_exts = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"}
        output_ext = output_path.suffix.lower()

        # Create temporary file list with absolute paths
        with tempfile.NamedTemporaryFile(
            mode="w+", delete=False, suffix=".txt"
        ) as tmp_file:
            for f in input_paths:
                tmp_file.write(f"file '{f.absolute()}'\n")
            tmp_file_path = tmp_file.name

        # Base command for concat
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            tmp_file_path,
        ]

        # Always re-encode for audio/video
        if output_ext in audio_exts:
            cmd += ["-c:a", audio_codec or "libmp3lame"]
        elif output_ext in video_exts:
            cmd += ["-c:v", video_codec or "libx264"]
            cmd += ["-c:a", audio_codec or "aac"]
        else:
            # Default to copy if unknown format
            cmd += ["-c", "copy"]

        cmd.append(str(output_path))
        run_ffmpeg(cmd)

        # Clean up temporary file
        Path(tmp_file_path).unlink(missing_ok=True)

        return str(output_path)

    except Exception as e:
        log.error(f"Error while merging media: {str(e)}", exc_info=True)
        return f"Error while merging media: {str(e)}"


@tool
def video_to_audio(
    input_file: str,
    output_file: str,
    audio_codec: Optional[str] = None,
) -> str:
    """
    Extract audio from a video file.

    Args:
        input_file (str): Path to the input video file.
        output_file (str): Path to the output audio file.
        audio_codec (Optional[str]): Audio codec to use.
            For WAV, 'pcm_s16le' is used automatically.

    Returns:
        str: Path to the created audio file or error message.
    """
    try:
        input_path = resolve_path(input_file)
        output_path = resolve_path(output_file)
        output_ext = output_path.suffix.lower()

        # Determine audio codec
        if output_ext == ".wav":
            codec = "pcm_s16le"
        else:
            codec = audio_codec or "libmp3lame"

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vn",  # disable video stream
            "-c:a",
            codec,
            str(output_path),
        ]

        run_ffmpeg(cmd)
        return str(output_path)

    except Exception as e:
        log.error(f"Error while extracting audio: {str(e)}", exc_info=True)
        return f"Error while extracting audio: {str(e)}"


@tool
def get_media_info(input_file: str) -> str:
    """
    Get key metadata of a media file in a readable format.

    Args:
        input_file (str): Path to the media file.

    Returns:
        str: Human-readable report with duration, codec, bitrate, resolution, etc.
    """
    try:
        input_path = resolve_path(input_file)

        # Run ffprobe and get JSON output
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            str(input_path),
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=True
        )
        metadata = json.loads(result.stdout)

        # Extract general info
        fmt = metadata.get("format", {})
        streams = metadata.get("streams", [])

        lines = [
            f"File: {input_path.name}",
            f"Format: {fmt.get('format_name', 'unknown')}",
            f"Duration: {float(fmt.get('duration', 0)):.2f} s",
            f"Size: {int(fmt.get('size', 0)) / 1024:.2f} KB",
            f"Bitrate: {int(fmt.get('bit_rate', 0)) / 1000:.2f} kb/s",
            "",
        ]

        # Stream-specific info
        for i, stream in enumerate(streams):
            stype = stream.get("codec_type", "unknown")
            codec = stream.get("codec_name", "unknown")
            lines.append(f"Stream #{i} ({stype}): {codec}")
            if stype == "video":
                width = stream.get("width", "?")
                height = stream.get("height", "?")
                fr = stream.get("r_frame_rate", "?")
                lines.append(
                    f"  Resolution: {width}x{height}, Frame rate: {fr}"
                )
            elif stype == "audio":
                ch = stream.get("channels", "?")
                sr = stream.get("sample_rate", "?")
                lines.append(f"  Channels: {ch}, Sample rate: {sr} Hz")

        return "\n".join(lines)

    except subprocess.CalledProcessError as e:
        log.error(f"FFprobe failed: {e.stderr}")
        return f"FFprobe failed: {e.stderr}"
    except Exception as e:
        log.error(
            f"Error while retrieving media info: {str(e)}", exc_info=True
        )
        return f"Error while retrieving media info: {str(e)}"


# Initialize media agent
log.debug("[agent:media_agent] Initialized")
media_agent = create_react_agent(
    model=model,
    tools=[
        split_media,
        merge_media,
        video_to_audio,
        get_media_info,
    ],
    prompt=PROMPT,
    name="media_agent",
)
