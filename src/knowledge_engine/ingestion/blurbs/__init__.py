"""
ingestion/blurbs  —  DOC-9
===========================
Contextual blurb generation: for each Segment, generate a 1-2 sentence
blurb that situates it within the source document, then prepend the blurb
to the segment's text before it becomes a Graphiti episode.

This is NOT optional — it is the primary mechanism that makes Graphiti's
entity extraction reliable on document-shaped (non-conversational) input.
See implementation plan §3.3 and §4 for why.

Owner: the teammate assigned to DOC-9.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
- BlurbGenerator class that:
    - Accepts a Segment + the full document's outline/title context
    - Calls the configured LLM (from config.py) to produce the blurb
    - Uses prompt caching: the document outline should be placed in the
      cached prefix so it is not re-sent (and re-billed) for every chunk
      from the same document (see implementation plan §8.2 point 3)
    - Returns a BlurbedSegment (original Segment + blurb string)
- Batch-mode support: ingestion is a background job, not real-time;
  use the LLM provider's async batch API for the blurb calls to reduce
  cost (typically ~50% discount vs synchronous calls)
- Blurb prompt template: keep it in a separate .txt or .jinja2 file
  inside this folder for easy iteration without touching Python code

What does NOT belong here
--------------------------
- LLM client initialisation → config.py (client is injected in)
- Segment splitting logic   → segmentation/

Key references
--------------
- Anthropic contextual retrieval:
  https://www.anthropic.com/engineering/contextual-retrieval
- Zep guidance on chunking + blurbs:
  https://help.getzep.com/chunking-large-documents
- Implementation plan §3.3, §4, §8.2
- DOC-9 acceptance criteria
"""
