"""Sort retrieved passages by how well they match the question."""


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, question, hits, k):
        if not hits:
            return []
        pairs = [(question, chunk.text) for chunk, _ in hits]
        scores = self.model.predict(pairs)
        ranked = [(chunk, float(score)) for (chunk, _), score in zip(hits, scores)]
        return sorted(ranked, key=lambda hit: hit[1], reverse=True)[:k]
