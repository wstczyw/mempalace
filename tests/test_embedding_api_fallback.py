"""openai-compat endpoint standing in for the local EmbeddingGemma: identity + local fallback."""

import pytest

import mempalace.embedding as embedding
from mempalace.config import MempalaceConfig


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(embedding, "_EF_CACHE", {})
    monkeypatch.setenv("MEMPALACE_CONFIG_DIR", str(tmp_path))
    for var in ("IDENTITY", "FALLBACK", "URL", "MODEL", "KEY"):
        monkeypatch.delenv(f"MEMPALACE_EMBEDDING_API_{var}", raising=False)
    monkeypatch.setenv("MEMPALACE_EMBEDDING_MODEL", "openai-compat")
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_MODEL", "m")


def _broken(monkeypatch):
    def boom(self, input):
        raise embedding.EmbeddingAPIError("down")

    monkeypatch.setattr(embedding.OpenAICompatEmbeddingFunction, "_remote", boom)


def test_identity_defaults_to_bare_name():
    assert embedding.current_model_name() == "openai-compat"


def test_identity_can_stand_in_for_local_model(monkeypatch):
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_IDENTITY", "embeddinggemma")
    assert embedding.current_model_name() == "embeddinggemma"
    assert MempalaceConfig().embedding_api_identity == "embeddinggemma"


def test_identity_ignores_unknown_values(monkeypatch):
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_IDENTITY", "something-else")
    assert embedding.current_model_name() == "openai-compat"


def test_no_fallback_raises(monkeypatch):
    _broken(monkeypatch)
    ef = embedding.get_embedding_function(model="openai-compat")
    with pytest.raises(embedding.EmbeddingAPIError):
        ef(["a"])


def test_fallback_needs_matching_identity(monkeypatch):
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_FALLBACK", "local")
    with pytest.raises(ValueError, match="embedding_api_identity"):
        embedding.get_embedding_function(model="openai-compat")


def test_fallback_runs_locally_and_skips_the_endpoint_while_down(monkeypatch):
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_IDENTITY", "embeddinggemma")
    monkeypatch.setenv("MEMPALACE_EMBEDDING_API_FALLBACK", "local")
    calls = {"remote": 0, "local": 0}

    def boom(self, input):
        calls["remote"] += 1
        raise embedding.EmbeddingAPIError("down")

    class Local:
        def __call__(self, input):
            calls["local"] += 1
            return [[1.0, 0.0]] * len(input)

    monkeypatch.setattr(embedding.OpenAICompatEmbeddingFunction, "_remote", boom)
    real = embedding.get_embedding_function
    monkeypatch.setattr(
        embedding,
        "get_embedding_function",
        lambda device=None, model=None: (
            Local() if model == "embeddinggemma" else real(device, model)
        ),
    )
    ef = embedding.get_embedding_function(model="openai-compat")
    assert ef(["a", "b"]) == [[1.0, 0.0]] * 2
    assert ef(["c"]) == [[1.0, 0.0]]
    assert calls == {"remote": 1, "local": 2}  # second call did not wait on the endpoint
