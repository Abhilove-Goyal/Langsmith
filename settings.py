from pydantic_settings import BaseSettings
from typing import Optional 

class SettingsConfig(BaseSettings):
    openrouter_api_key : Optional[str] = None
    llm_model : Optional[str] = None
    use_local_model : Optional[bool] = False
    embedding_model : Optional[str] = "sentence-transformers/all-MiniLM-L6-v2"
    class Config:
        env_file = ".env"
        extra = "ignore"
Settings = SettingsConfig()