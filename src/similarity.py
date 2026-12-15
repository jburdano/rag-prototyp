import numpy as np


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Berechnet die Kosinus-Ähnlichkeit zwischen einem Vektor und jeder Zeile einer Matrix.

    Die Vektoren werden vorher normiert, damit das Ergebnis im Bereich [-1, 1] liegt.
    """
    query_norm = query / np.linalg.norm(query)
    matrix_norm = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix_norm @ query_norm


def top_k(scores: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Gibt die Indizes und Scores der k höchsten Werte absteigend sortiert zurück."""
    k = min(k, len(scores))
    best = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]
