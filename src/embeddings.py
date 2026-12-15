import numpy as np
import requests

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "qwen3-embedding:0.6b"


def embed_texts(texts: list[str]) -> np.ndarray:
    """Erzeugt Embeddings für eine Liste von Texten über die Ollama-API.

    Gibt ein Array mit der Form (n_texte, dim) als float32 zurück.
    """
    response = requests.post(
        OLLAMA_URL,
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    return np.asarray(response.json()["embeddings"], dtype=np.float32)
