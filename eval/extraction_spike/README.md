# Phase 0 Spike — Scratch Space  (DOC-33)
# =========================================
# This folder is scratch space for the Phase 0 validation spike.
# Nothing here is production code. Its purpose is to de-risk the
# "build on Graphiti" decision before investing in the full pipeline.
#
# Phase 0 goals (implementation plan §9):
#   1. Stand up FalkorDB + Graphiti locally via Docker
#   2. Manually feed 15–20 real document chunks as episodes
#      with region and GL/AGL metadata attached
#   3. Confirm:
#       (a) custom entity/edge types (from graph/schema/) behave as expected
#       (b) group_id querying works as documented — can you query one region?
#           Can you query across all regions?
#       (c) a hand-crafted GL→AGL contradiction correctly triggers temporal
#           supersession (the older GL edge gets a closed validity window)
#
# If any of (a), (b), or (c) doesn't hold on real data, it is FAR better
# to discover it here than after the full ingestion pipeline is built.
#
# WHAT TO PUT IN THIS FOLDER:
#   - spike.py or spike.ipynb: a minimal script that:
#       * connects to FalkorDB/Neo4j via Graphiti directly
#       * calls graphiti.add_episode() for 15-20 hand-crafted chunks
#       * runs a few search() calls and prints the results
#       * tests one GL + one AGL episode about the same entity and checks
#         the temporal state of the resulting edges
#   - sample_chunks.yaml or sample_chunks.json: the 15-20 real (or
#     realistic) chunk texts + metadata you'll feed in
#   - spike_results.md: a markdown log of what you found — this becomes
#     the go/no-go decision document for the rest of the build
#
# Delete or archive this folder after the spike is complete and decisions
# are documented in spike_results.md.
#
# DO NOT import from this folder in any src/ code. It is dev scratch, not
# part of the package.
