# No LangChain in this file: pydantic-settings loads values from .env.
# langchain used here (indirectly): these settings are passed to
# ChatGoogleGenerativeAI in chains.py. Keeping the model name and API key out of
# the code means you can switch Gemini models just by editing .env.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str
    default_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
