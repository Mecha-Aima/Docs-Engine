import asyncio
import os
from knowledge_engine.ingestion.blurbs import BlurbGenerator

async def run_test():
    print("Initializing Contextual Blurb Generator...")
    # NOTE: Requires the model configured via LLM_MODEL to be loaded and
    # reachable at LLM_BASE_URL (see .env) -- for LM Studio, `lms load <model>`.
    generator = BlurbGenerator()
    
    # 1. Mock the full document (This is the giant text that gets cached by the LLM)
    full_document = """
    COMPANY HANDBOOK 2026
    
    Section 1: Work Hours
    Employees are expected to be online from 9 AM to 5 PM EST. 
    Overtime must be approved by the regional director.
    
    Section 2: Equipment Request
    All equipment requests for laptops and keyboards must go through the IT portal.
    Do not purchase equipment independently; it will not be reimbursed.
    """
    
    # 2. Mock the chunks received from the DOC-8 teammate
    simulated_doc8_chunks = [
        {
            "id": "chunk_001",
            "text": "Overtime must be approved by the regional director."
        },
        {
            "id": "chunk_002",
            "text": "Do not purchase equipment independently; it will not be reimbursed."
        }
    ]
    
    print("\n[DOC-8 -> DOC-9 Handoff]")
    print(f"Received {len(simulated_doc8_chunks)} raw chunks.")
    
    print("\n[Running Async LLM Contextual Injection (Triggering Prompt Caching...)]")
    enriched_chunks = await generator.generate_blurbs(simulated_doc8_chunks, full_document)
    
    print("\n[Finished DOC-9 Output Ready for Graphiti!]")
    for chunk_id, blurb_text in enriched_chunks.items():
        print("-" * 60)
        print(f"ID: {chunk_id}")
        print(f"Blurb:\n{blurb_text}")

if __name__ == "__main__":
    asyncio.run(run_test())
