import numpy as np

from compliance_planner.ingestion import ClauseEmbedder


def test_bge_base_embedder_semantic_alignment() -> None:
    embedder = ClauseEmbedder()
    assert embedder.dimensions == 768

    passages = [
        "All black box algorithms where logic is undisclosed require Research Analyst registration.",
        "Annual fire safety drill checklist for commercial buildings.",
    ]
    vecs = embedder.embed_passages(passages)
    query = embedder.embed_query("selling a strategy whose logic is hidden from subscribers")
    assert len(vecs) == 2
    assert len(query) == 768

    sim_match = float(np.dot(query, vecs[0]))
    sim_other = float(np.dot(query, vecs[1]))
    assert sim_match > sim_other
