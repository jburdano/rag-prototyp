from pathlib import Path

from src.embeddings import embed_texts
from src.similarity import cosine_similarity, top_k


def load_chunks(folder: str = "data/raw") -> list[dict]:
    """Lädt alle .txt-Dateien als Chunks mit Quellenangabe."""
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            chunks.append({"source": path.name, "text": text})
    return chunks


class Retriever:
    """Hält Chunks und ihre Embeddings, damit sie nur einmal berechnet werden."""

    def __init__(self, folder: str = "data/raw"):
        self.chunks = load_chunks(folder)
        self.vecs = embed_texts([c["text"] for c in self.chunks])

    def search(self, question: str, k: int = 3) -> list[dict]:
        q_vec = embed_texts([question])[0]
        scores = cosine_similarity(q_vec, self.vecs)
        return [
            {
                "source": self.chunks[idx]["source"],
                "score": score,
                "text": self.chunks[idx]["text"],
            }
            for idx, score in top_k(scores, k)
        ]
