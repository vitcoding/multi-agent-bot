import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GlobalSettings(BaseSettings):
    project_name: str = Field(default="Multi Agent Bot")
    base_dir: str = Field(
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )


class AISettings(BaseSettings):
    """
    AI Provider configuration settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ai_",
        extra="ignore",
    )

    provider: str = Field(default="ollama")


class LoggerSettings(BaseSettings):
    """
    Logger configuration settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="log_",
        extra="ignore",
    )

    level: str = Field(default="INFO")


class OllamaSettings(BaseSettings):
    """
    Ollama configuration settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ollama_",
        extra="ignore",
    )

    protocol: str = Field(default="http")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=11434)
    model: str = Field(default="gpt-oss:20b")

    @property
    def url(self) -> str:
        return f"{self.protocol}://{self.host}:{self.port}"


class OpenAISettings(BaseSettings):
    """
    OpenAI configuration settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="openai_",
        extra="ignore",
    )

    api_key: str
    model: str = Field(default="gpt-4")


class Settings(BaseSettings):
    """
    Base configuration settings class.
    """

    global_: GlobalSettings = GlobalSettings()
    logger: LoggerSettings = LoggerSettings()
    ai: AISettings = AISettings()
    ollama: OllamaSettings = OllamaSettings()
    openai: OpenAISettings = OpenAISettings()


settings = Settings()
