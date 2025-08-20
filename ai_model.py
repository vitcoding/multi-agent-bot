from langchain_ollama.chat_models import ChatOllama
from langchain_openai import ChatOpenAI

from core.config import settings
from core.logger import configure_logger

log = configure_logger(__name__, log_to_file=True)

# Initialize models
model_ollama = ChatOllama(
    base_url=settings.ollama.url,
    model=settings.ollama.model,
    temperature=0.3,
)

model_openai = ChatOpenAI(
    api_key=settings.openai.api_key,
    model=settings.openai.model,
    temperature=0.3,
)

# Select active model based on config
log.info(f"[AI Provider] {settings.ai.provider}")
match settings.ai.provider:
    case "ollama":
        model = model_ollama
        log.info(f"[model] Using Ollama model '{settings.ollama.model}'")
    case "openai":
        model = model_openai
        log.info(f"[model] Using OpenAI model '{settings.openai.model}'")
    case _:
        model = model_ollama  # fallback
        log.warning(
            f"[model] Unknown AI provider '{settings.ai.provider}', "
            "defaulting to Ollama"
        )
