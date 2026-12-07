from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-2506"
    mistral_base_url: str = "https://api.mistral.ai/v1"

    exa_api_key: str = ""

    database_url: str = "postgresql://agent:agent@localhost:5432/agent_checkpoints"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "multi-agent-research"

    cors_origins: str = "*"

    max_budget_per_run: float = 0.50
    max_revisions: int = 3
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Agent runtime controls
    checkpointing_enabled: bool = True
    checkpoint_pool_max_size: int = 10
    search_max_iterations: int = 3
    max_sources_per_run: int = 20
    max_compile_attempts: int = 3
    compile_pdfs: bool = True

    # Supervisor recovery budgets
    max_search_rounds: int = 1
    max_analyst_rounds: int = 1

    # Human-in-the-loop: pauses after planning until /research/approve is called
    human_approval: bool = False


settings = Settings()
