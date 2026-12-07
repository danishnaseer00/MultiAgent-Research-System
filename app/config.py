from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # DeepSeek is OpenAI-compatible. The second alias keeps the old typo in
    # existing local .env files working.
    deepseek_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("DEEPSEEK_API_KEY", "deepseep_api"),
    )
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_timeout_seconds: int = 120

    # Per-million-token prices used to enforce the per-run budget.
    # Override these to match your DeepSeek plan.
    llm_input_price_per_mtok: float = 0.28
    llm_output_price_per_mtok: float = 1.10

    exa_api_key: str = ""

    database_url: str = "postgresql://agent:agent@localhost:5432/agent_checkpoints"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "multi-agent-research"

    cors_origins: str = "*"

    max_budget_per_run: float = 0.50
    max_revisions: int = 3
    max_run_seconds: int = 900
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Agent runtime controls
    checkpointing_enabled: bool = True
    checkpoint_pool_max_size: int = 10
    search_max_iterations: int = 3
    max_sources_per_run: int = 20
    max_compile_attempts: int = 3
    compile_pdfs: bool = True

    # Parallel search fan-out: first N planned queries across providers.
    search_fanout_queries: int = 4
    max_search_workers: int = 8

    # Supervisor recovery budgets
    max_search_rounds: int = 1
    max_analyst_rounds: int = 1

    # Human-in-the-loop: pauses after planning until /research/approve is called
    human_approval: bool = False


settings = Settings()
