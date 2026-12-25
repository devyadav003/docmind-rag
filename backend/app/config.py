from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = (
        "postgresql+psycopg://docmind:docmind_dev_password@localhost:5433/docmind"
    )
    embedding_dim: int = 384

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()