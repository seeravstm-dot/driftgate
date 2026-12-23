"""Settings from the environment or a .env file."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from driftgate.logs import LogLevel


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DRIFTGATE_", env_file=".env", extra="ignore")

    reference_rows: int = Field(default=100_000, ge=1_000)
    parallel: int = Field(default=4, ge=1)
    log_level: LogLevel = "warning"
    log_json: bool = False
