"""Local document retrieval and a sequential multi-agent workflow."""
from dataclasses import asdict, dataclass
from io import BytesIO
import json
from collections import Counter
import math
import os
from pathlib import Path
import re

import faiss
import numpy as np
import requests
from pypdf import PdfReader


@dataclass
class Chunk:
    source: str
    page: int
    text: str


def split_text(text: str, size: int = 180, overlap: int = 35) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > overlap >= 0")
    words = re.findall(r"\S+", text)
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def read_document(name: str, content: bytes) -> list[Chunk]:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        pages = [page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages]
    elif suffix in {".txt", ".md"}:
        pages = [content.decode("utf-8-sig")]
    else:
        raise ValueError("Supported files: PDF, TXT and Markdown")
    return [Chunk(name, page, part) for page, text in enumerate(pages, 1)
            for part in split_text(text)]


class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True),
                          dtype="float32")


class VectorStore:
    def __init__(self, embedder, directory: Path):
        self.embedder = embedder
        self.directory = Path(directory)
        self.chunks = []
        self.index = None

    def load(self):
        metadata = self.directory / "metadata.json"
        if not metadata.exists():
            return
        data = json.loads(metadata.read_text())
        if data["model"] != self.embedder.model_name:
            raise ValueError("Embedding model differs from saved index")
        index = faiss.read_index(str(self.directory / "vectors.faiss"))
        chunks = [Chunk(**item) for item in data["chunks"]]
        if index.ntotal != len(chunks):
            raise ValueError("Index and metadata do not match")
        self.index, self.chunks = index, chunks

    def replace(self, chunks):
        if not chunks:
            raise ValueError("No readable text found")
        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.directory / "vectors.faiss"))
        (self.directory / "metadata.json").write_text(json.dumps({
            "model": self.embedder.model_name,
            "chunks": [asdict(chunk) for chunk in chunks],
        }, ensure_ascii=False))
        self.index, self.chunks = index, list(chunks)

    def add_documents(self, chunks):
        if not chunks:
            raise ValueError("No readable text found")
        names = {chunk.source for chunk in chunks}
        self.replace([c for c in self.chunks if c.source not in names] + list(chunks))

    def remove_document(self, name):
        remaining = [c for c in self.chunks if c.source != name]
        if remaining:
            self.replace(remaining)
        else:
            self.clear()

    def clear(self):
        for filename in ("metadata.json", "vectors.faiss"):
            (self.directory / filename).unlink(missing_ok=True)
        self.chunks, self.index = [], None

    def documents(self):
        return sorted({c.source for c in self.chunks})

    def search(self, question, k=4):
        if self.index is None or not self.chunks:
            return []
        scores, ids = self.index.search(self.embedder.encode([question]),
                                        min(max(1, k), len(self.chunks)))
        return [(self.chunks[int(i)], float(score))
                for i, score in zip(ids[0], scores[0]) if i >= 0]


    def hybrid_search(self, question, k=4):
        """Combine semantic and keyword rankings using reciprocal rank fusion."""
        if self.index is None or not self.chunks:
            return []
        limit = min(max(k * 3, 1), len(self.chunks))
        _, ids = self.index.search(self.embedder.encode([question]), limit)
        semantic = [int(i) for i in ids[0] if i >= 0]
        tokenize = lambda text: re.findall(r"\w+", text.lower())
        documents = [Counter(tokenize(c.text + " " + c.source)) for c in self.chunks]
        terms = set(tokenize(question))
        average = sum(sum(d.values()) for d in documents) / len(documents) or 1
        frequencies = {t: sum(t in d for d in documents) for t in terms}
        lexical = []
        for i, doc in enumerate(documents):
            length = sum(doc.values())
            score = 0.0
            for term in terms:
                frequency = doc[term]
                if frequency:
                    inverse = math.log(1 + (len(documents) - frequencies[term] + 0.5)
                                       / (frequencies[term] + 0.5))
                    score += inverse * frequency * 2.2 / (
                        frequency + 1.2 * (0.25 + 0.75 * length / average))
            if score > 0:
                lexical.append((i, score))
        lexical.sort(key=lambda item: (-item[1], item[0]))
        fused = {}
        for ranking in (semantic, [i for i, _ in lexical[:limit]]):
            for rank, index in enumerate(ranking, 1):
                fused[index] = fused.get(index, 0.0) + 1 / (60 + rank)
        ranked = sorted(fused, key=lambda i: (-fused[i], i))[:max(k, 1)]
        return [(self.chunks[i], fused[i]) for i in ranked]


class Groq:
    def __init__(self, model="llama-3.3-70b-versatile"):
        self.model = model
        self.api_key = os.environ.get("GROQ_API_KEY", "")

    def generate(self, system, prompt):
        if not self.api_key:
            raise ValueError("Set GROQ_API_KEY in the terminal before starting the app.")
        response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }, json={
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
        }, timeout=180)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class KnowledgeAssistant:
    def __init__(self, store, llm):
        self.store, self.llm = store, llm

    def answer(self, question, k=4, memory="", reranker=None):
        from knowledge_assistant.workflow import run_workflow
        return run_workflow(self.store, self.llm, question, k, memory, reranker)
