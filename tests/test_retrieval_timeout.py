"""
Retrieval resilience tests — offline. Run-time searches embed the query through
the same bounded OpenAI client the agents use, so a stuck embedding call cannot
hang a change order (it previously went through Chroma's own client, with no
timeout of ours).
"""
from __future__ import annotations


def test_search_embedding_client_has_bounded_timeout():
    from change_order_agent.utils.llm import MAX_RETRIES, REQUEST_TIMEOUT
    from change_order_agent.utils.retrieval_utils import get_embedding_client

    client = get_embedding_client()
    assert client.timeout == REQUEST_TIMEOUT
    assert client.max_retries == MAX_RETRIES


def test_retrieve_queries_with_our_embedding_not_chromas(monkeypatch):
    """retrieve() must pass a precomputed embedding, so Chroma makes no API call."""
    import change_order_agent.utils.retrieval_utils as ru

    seen = {}

    class _FakeCollection:
        def query(self, **kwargs):
            seen.update(kwargs)
            return {"documents": [["clause text"]]}

    monkeypatch.setattr(ru, "get_collection", lambda name: _FakeCollection())
    monkeypatch.setattr(ru, "embed_query", lambda text: [0.1, 0.2, 0.3])

    docs = ru.retrieve("electrical MRI", "contract_corpus", top_k=6)

    assert docs == ["clause text"]
    assert seen["query_embeddings"] == [[0.1, 0.2, 0.3]]
    assert "query_texts" not in seen


def test_retrieve_returns_empty_when_embedding_fails(monkeypatch):
    """A timed-out or failed embedding call degrades to 'no results', never a crash."""
    import change_order_agent.utils.retrieval_utils as ru

    def _timeout(text):
        raise TimeoutError("embedding call timed out")

    monkeypatch.setattr(ru, "get_collection", lambda name: object())
    monkeypatch.setattr(ru, "embed_query", _timeout)

    assert ru.retrieve("anything", "contract_corpus", top_k=6) == []
