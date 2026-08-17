import asyncio
import os
import sys
from pathlib import Path

# Insert src into PYTHONPATH
sys.path.insert(0, str(Path.cwd() / "src"))

from dotenv import load_dotenv
load_dotenv(Path.cwd() / ".env")

from knowledge_engine.config import get_llm_client, get_settings

async def main():
    try:
        llm = get_llm_client()
        settings = get_settings()
        print(f"Using model: {settings.llm_model}")
        print(f"Using provider: {settings.llm_provider}")
        resp = await llm.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": "Test prompt"}
            ],
            temperature=0.2,
            max_tokens=50,
        )
        print("Success:")
        print(resp.choices[0].message.content)
    except Exception as e:
        print("Error:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
