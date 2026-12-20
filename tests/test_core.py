import numpy as np
import pytest

from knowledge_assistant.core import Chunk, KnowledgeAssistant, VectorStore, read_document, split_text


class FakeEmbedder:
    model_name = "fake"

    def encode(self, texts):
        return np.asarray([[float("Cedar" in t), float("travel" in t), 0.1]
                           for t in texts], dtype="float32")


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append((system, prompt))
        return "Supported [1]"


def test_chunks():
    assert split_text("a b c d e", 3, 1) == ["a b c", "c d e"]
    with pytest.raises(ValueError):
        split_text("a", 2, 2)
    assert read_document("notes.txt", b"hello world") == [Chunk("notes.txt", 1, "hello world")]


def test_store_and_workflow(tmp_path):
    store = VectorStore(FakeEmbedder(), tmp_path)
    store.replace([Chunk("a.txt", 1, "Cedar release"), Chunk("b.txt", 1, "travel policy")])
    loaded = VectorStore(FakeEmbedder(), tmp_path)
    loaded.load()
    assert loaded.search("Cedar", 1)[0][0].source == "a.txt"
    llm = FakeLLM()
    result = KnowledgeAssistant(loaded, llm).answer("Cedar", 1)
    assert len(llm.calls) == 2
    assert result["sources"][0]["source"] == "a.txt"
    assert result["review"]


def test_empty_store(tmp_path):
    result = KnowledgeAssistant(VectorStore(FakeEmbedder(), tmp_path), FakeLLM()).answer("hello")
    assert result["sources"] == []


def test_hybrid_keyword_match(tmp_path):
    store = VectorStore(FakeEmbedder(), tmp_path)
    store.replace([Chunk("a.txt", 1, "Cedar release"),
                   Chunk("b.txt", 1, "travel ZX438 policy")])
    assert store.hybrid_search("ZX438", 1)[0][0].source == "b.txt"


def test_bounded_retry(tmp_path):
    class RetryLLM:
        def __init__(self):
            self.calls = 0

        def generate(self, system, prompt):
            self.calls += 1
            if system.startswith("Check"):
                return "RETRY More evidence needed"
            if system.startswith("Rewrite"):
                return "Cedar"
            return "Answer [1]"

    store = VectorStore(FakeEmbedder(), tmp_path)
    store.replace([Chunk("a.txt", 1, "Cedar release")])
    llm = RetryLLM()
    result = KnowledgeAssistant(store, llm).answer("Cedar")
    assert result["trace"].count("Hybrid retrieval") == 2
    assert result["trace"].count("Query rewrite") == 1
    assert llm.calls == 5


def test_document_management(tmp_path):
    store = VectorStore(FakeEmbedder(), tmp_path / "index")
    store.add_documents([Chunk("a.txt", 1, "Cedar release")])
    store.add_documents([Chunk("b.txt", 1, "travel policy")])
    assert store.documents() == ["a.txt", "b.txt"]
    store.add_documents([Chunk("a.txt", 1, "Cedar updated")])
    assert len(store.chunks) == 2
    store.remove_document("a.txt")
    loaded = VectorStore(FakeEmbedder(), tmp_path / "index")
    loaded.load()
    assert loaded.documents() == ["b.txt"]
    loaded.remove_document("b.txt")
    fresh = VectorStore(FakeEmbedder(), tmp_path / "index")
    fresh.load()
    assert fresh.documents() == []


def test_chat_history(tmp_path):
    from knowledge_assistant.history import ChatHistory
    history = ChatHistory(tmp_path / "history.sqlite3")
    ident = history.create()
    messages = [{"role": "user", "text": "When does Cedar ship?"},
                {"role": "assistant", "result": {"answer": "Friday [1]"}}]
    history.append(ident, messages)
    reopened = ChatHistory(tmp_path / "history.sqlite3")
    assert reopened.messages(ident) == messages
    assert reopened.list_conversations()[0] == (ident, "When does Cedar ship?")


def test_reranking_and_memory(tmp_path):
    from knowledge_assistant.memory import recent_context

    class FakeReranker:
        def rerank(self, question, hits, k):
            return list(reversed(hits))[:k]

    memory = recent_context([
        {"role": "user", "text": "Tell me about Cedar"},
        {"role": "assistant", "result": {"answer": "Cedar ships Friday"}},
    ])
    assert "Cedar ships Friday" in memory
    store = VectorStore(FakeEmbedder(), tmp_path)
    store.replace([Chunk("a.txt", 1, "Cedar release"), Chunk("b.txt", 1, "travel policy")])
    llm = FakeLLM()
    result = KnowledgeAssistant(store, llm).answer("When does it ship?", 1, memory, FakeReranker())
    assert "Cross-Encoder reranking" in result["trace"]
    assert len(result["sources"]) == 1
    assert memory in llm.calls[0][1]
