import sys
sys.path.insert(0, 'src')

from knowledge_engine.config import get_settings

s = get_settings()
print(f'llm_api_key: {s.llm_api_key!r}')
print(f'embedding_api_key: {s.embedding_api_key!r}')
print(f'llm_provider: {s.llm_provider!r}')

# Check what dotenv sees
from dotenv import dotenv_values
v1 = dotenv_values('.env')
v2 = dotenv_values('infra/.env.example')
print(f'.env LLM_API_KEY: {v1.get("LLM_API_KEY", "MISSING")!r}')
print(f'infra/.env.example LLM_API_KEY: {v2.get("LLM_API_KEY", "MISSING")!r}')
