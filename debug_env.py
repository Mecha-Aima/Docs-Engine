from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class S(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=('.env', 'infra/.env.example'),
        env_file_encoding='utf-8'
    )
    llm_api_key: str = ''

s = S()
print('prefix:', s.llm_api_key[:12])
print('.env exists:', Path('.env').exists())
print('infra/.env.example exists:', Path('infra/.env.example').exists())
print('.env size:', Path('.env').stat().st_size if Path('.env').exists() else 'N/A')
