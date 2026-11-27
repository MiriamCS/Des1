from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JOBFIT_", env_file=".env", extra="ignore")

    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    checkpoint_db: str = ".jobfit/checkpoints.sqlite"


def build_model(settings: Settings) -> BaseChatModel:
    # No temperature and no thinking budget: current Claude models reject sampling
    # parameters and manage their own (adaptive) thinking. Effort is the depth control.
    return ChatAnthropic(
        model=settings.model,
        max_tokens=settings.max_tokens,
        output_config={"effort": settings.effort},
    )
