"""
retrieval/tuning/  —  DOC-25
==============================
Signal rank-contribution weights for weighted RRF fusion.

DOC-25 acceptance criteria:
  "Bias toward BM25 for proper nouns, feature codes, and part numbers
   since embedding matching is measurably weaker on alphanumeric tokens."

Original spec called for lexical_weight + semantic_weight summing to 1.0
(score blending). That was respecced because Graphiti fuses BM25 and cosine
via Reciprocal Rank Fusion (RRF), which is rank-based — no score weights
exist in the package. The correct lever is the rank-contribution weight in
fusion.weighted_rrf(), defined by SignalWeights in fusion.py.

This module is a thin loader: it reads weights.yaml and returns a
SignalWeights instance for KnowledgeSearcher to pass to weighted_rrf().
SignalWeights is the single authoritative weight type — no parallel
WeightConfig class.

Tuning workflow
---------------
1. Adjust lexical / semantic / graph in retrieval/tuning/weights.yaml.
2. Run:  uv run python eval/run_eval.py
3. Read eval/eval_report.json → recall@3, MRR, must_not_outrank.
4. Iterate. Target: recall@3 = 9/10, MRR >= 0.87.

Owner: DOC-25 (Mahad).
Epic:  Retrieval (DOC-23 through DOC-39)
"""

from __future__ import annotations

from pathlib import Path

import yaml

from knowledge_engine.retrieval.fusion import SignalWeights

# Default weights applied when weights.yaml is missing or a key is absent.
# lexical > semantic: enterprise technical corpora (feature codes, part
# numbers, region names) are alphanumeric-heavy, where BM25 outperforms
# cosine embeddings measurably (DOC-25 acceptance criterion).
_DEFAULT_WEIGHTS = SignalWeights(lexical=2.0, semantic=1.0, graph=1.0)

_WEIGHTS_PATH = Path(__file__).parent / "weights.yaml"


def load_weights(path: Path | None = None) -> SignalWeights:
    """
    Load signal weights from YAML and return a validated SignalWeights.

    Args:
        path: Override path to a weights YAML file. Defaults to
              ``retrieval/tuning/weights.yaml`` alongside this module.

    Returns:
        A ``SignalWeights`` instance. Validation (non-negative, at least one
        non-zero) is enforced by ``SignalWeights.__post_init__``.

    Notes:
        If the file is missing, ``_DEFAULT_WEIGHTS`` is returned so the
        searcher works even before the file has been committed.
    """
    resolved = path or _WEIGHTS_PATH
    try:
        with open(resolved, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return _DEFAULT_WEIGHTS

    return SignalWeights(
        lexical=float(data.get("lexical", _DEFAULT_WEIGHTS.lexical)),
        semantic=float(data.get("semantic", _DEFAULT_WEIGHTS.semantic)),
        graph=float(data.get("graph", _DEFAULT_WEIGHTS.graph)),
    )
