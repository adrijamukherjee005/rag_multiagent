import hashlib

import pytest

import vectorstore.chroma_store as cs


class FakeEmbeddings:
    """Deterministic unit vectors: identical text -> identical vector, different text -> far apart."""

    def embed_query(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        v = [b - 127.5 for b in h[:16]]
        n = sum(x * x for x in v) ** 0.5
        return [x / n for x in v]


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(cs, "get_embeddings", lambda: FakeEmbeddings())
    c = cs.SemanticCache()
    c.clear()
    yield c
    c.clear()


def test_hit_only_for_same_data_version(cache):
    cache.store("pea protein gelation?", {"answer": "A", "plot": {"file_path": "x.png", "base64_png": "...."}}, "v1")
    hit = cache.lookup("pea protein gelation?", "v1")
    assert hit["answer"] == "A" and hit["_cache_similarity"] > 0.99
    assert "base64_png" not in hit["plot"]  # heavy image bytes are never cached
    assert cache.lookup("pea protein gelation?", "v2") is None  # re-ingestion invalidates
    assert cache.lookup("completely different question", "v1") is None


def test_survives_collection_recreated_by_another_process(cache):
    cache.store("q", {"answer": "A"}, "v1")
    cs._client().delete_collection(cs.settings.chroma_cache_collection)  # what an old external clear did
    assert cache.lookup("q", "v1") is None
    cache.store("q", {"answer": "B"}, "v1")
    assert cache.lookup("q", "v1")["answer"] == "B"
