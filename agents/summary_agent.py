import json
from pathlib import Path

import docx
import PyPDF2
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from ai_model import model
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

# --- PROMPTS ---

PROMPT_SUMMARY = (
    "You are a summary assistant.\n"
    "Your ONLY task is to analyze the given text and return a JSON with:\n"
    "- main_idea: the core idea in one sentence\n"
    "- short_summary: a brief summary\n"
    "- key_tags: a list of important tags\n"
    "- key_characters: a list of main characters mentioned\n"
    "STRICT RULES:\n"
    "- ALWAYS respond with EXACTLY this JSON structure.\n"
    "- NEVER add any extra text or explanations.\n"
    "- If text is empty, return an empty JSON: {}"
)

PROMPT = (
    "You are an agent that can summarize text using the available tools.\n"
    "Tools:\n"
    "- summarize_text(text)\n"
    "- summarize_file(file_path)\n"
    "STRICT RULES:\n"
    "- Always use the tools to get the summary.\n"
    "- NEVER generate the summary manually.\n"
    "- Respond only through the tools and their outputs."
)


# --- File reading utilities ---


def resolve_path(file_path: str) -> Path:
    """
    Resolve the given file path and return an absolute Path object.
    """
    return Path(file_path).resolve()


def read_file(file_path: str) -> str:
    """
    Read text content from TXT, PDF, or DOCX files.
    Logs errors and returns a descriptive message if reading fails.

    Args:
        file_path (str): Path to the input file.

    Returns:
        str: The extracted text or an error message if file cannot be read.
    """
    path = resolve_path(file_path)
    if not path.exists():
        error_msg = f"File not found: {path}"
        log.error(error_msg)
        return error_msg

    ext = path.suffix.lower()
    try:
        if ext == ".txt":
            return path.read_text(encoding="utf-8")
        elif ext == ".pdf":
            text = ""
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() or ""
            return text
        elif ext == ".docx":
            doc = docx.Document(path)
            return "\n".join([p.text for p in doc.paragraphs])
        else:
            warning_msg = f"Unsupported file type: {ext}"
            log.warning(warning_msg)
            return warning_msg
    except Exception as e:
        error_msg = f"Error reading file {path}: {str(e)}"
        log.error(error_msg, exc_info=True)
        return error_msg


# --- Summary generation ---


def generate_summary(text: str) -> dict:
    """
    Generate a JSON summary of the input text using the model.

    Args:
        text (str): Text to summarize.

    Returns:
        dict: JSON containing main_idea, short_summary, key_tags, key_characters.
              Returns empty dict if input is empty or an error occurs.
    """
    if not text.strip():
        return {}

    try:
        # Use invoke and get the content string
        ai_message = model.invoke(f"{PROMPT_SUMMARY}\n\nText:\n{text}")
        response_text = ai_message.content
        log.debug(
            "[summary_agent: generate_summary]\n"
            f"response_text:\n{response_text}"
        )
        return json.loads(response_text)
    except Exception as e:
        log.error(f"Error generating summary: {str(e)}", exc_info=True)
        return {}


# --- Tools ---


@tool
def summarize_text(text: str) -> dict:
    """
    Tool to summarize plain text.

    Args:
        text (str): Input text to summarize.

    Returns:
        dict: JSON summary with main_idea, short_summary, key_tags, key_characters.
    """
    return generate_summary(text)


@tool
def summarize_file(file_path: str) -> dict:
    """
    Tool to summarize text from a file (TXT, PDF, DOCX).

    Args:
        file_path (str): Path to the input file.

    Returns:
        dict: JSON summary with main_idea, short_summary, key_tags, key_characters.
    """
    text = read_file(file_path)
    return generate_summary(text)


# --- Initialize agent ---

log.debug("[agent:summary_agent] Initialized")
summary_agent = create_react_agent(
    model=model,
    tools=[
        summarize_text,
        summarize_file,
    ],
    prompt=PROMPT,
    name="summary_agent",
)
