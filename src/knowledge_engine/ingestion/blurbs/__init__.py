"""
ingestion/blurbs  —  DOC-9
===========================
Contextual blurb generation: for each Segment, generate a 1-2 sentence
blurb that situates it within the source document, then prepend the blurb
to the segment's text before it becomes a Graphiti episode.
"""

import os
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from openai import AsyncOpenAI
import logging

logger = logging.getLogger(__name__)

class BlurbGenerator:
    """
    Contextual Blurb generator that processes DOC-8 semantic chunks and leverages 
    LLM prompt caching to situate them within their parent document.
    """
    
    def __init__(self, api_key: str = None, model: str = "openrouter/openai/gpt-4o-mini"):
        """
        Initializes the BlurbGenerator. We default to gpt-4o-mini via OpenRouter for high-speed,
        extremely low-cost blurb generation that triggers massive caching discounts.
        """
        # Assume OpenAI compatibility for standardising calls (OpenRouter proxy)
        api_key = api_key or os.getenv("OPENROUTER_API_KEY") 
        if not api_key:
            logger.warning("[WARNING] No OPENROUTER_API_KEY found in environment variables.")
            
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key or "DUMMY_KEY"
        )
        self.model = model
        
        # Load the heavily-cached prompt template 
        prompt_path = Path(__file__).parent / "blurb_prompt.txt"
        if prompt_path.exists():
            with open(prompt_path, "r", encoding="utf-8") as f:
                self.template = f.read()
        else:
            self.template = "Document: {{WHOLE_DOCUMENT}}\nChunk: {{CHUNK_TEXT}}\nWrite a 1-sentence context blurb."
                
    async def _generate_single_blurb(self, chunk: Dict[str, Any], full_document_text: str) -> Dict[str, Any]:
        """Runs a single chunk against the LLM, preserving the prefix for caching constraints."""
        prompt = self.template.replace("{{WHOLE_DOCUMENT}}", full_document_text).replace("{{CHUNK_TEXT}}", chunk["text"])
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=150
            )
            # Fulfills data contract: pre-pend the contextual blurb directly into the segment text
            blurb_text = response.choices[0].message.content.strip()
            chunk["blurb"] = blurb_text
            chunk["text"] = f"[Context: {blurb_text}]\n\n{chunk['text']}"
        except Exception as e:
            logger.error(f"Failed to generate blurb for chunk {chunk.get('id', 'Unknown')}: {e}")
            chunk["blurb"] = ""
            
        return chunk

    async def generate_blurbs(self, chunks: List[Dict[str, Any]], full_document_text: str) -> List[Dict[str, Any]]:
        """
        Concurrently generates blurbs for all chunks from a single document.
        Because full_document_text is static across all requests, OpenRouter/Anthropic 
        will automatically cache the prefix, saving roughly ~90% cost per API call.
        """
        tasks = [self._generate_single_blurb(chunk, full_document_text) for chunk in chunks]
        results = await asyncio.gather(*tasks)
        return list(results)
