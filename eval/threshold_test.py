"""Schwellenwert-Test für das RAG-Retrieval.

Dieses Skript bettet eine Liste von Testfragen in Vektoren ein, vergleicht sie
mit den Vektoren der Textausschnitte aus ``data/raw/`` und schreibt die besten
Treffer mit Scores in eine CSV-Datei. Am Ende wird der Bereich ausgegeben, in
dem ein Schwellenwert liegen müsste, um passende von irrelevanten Fragen zu
trennen.

Aufruf (über das Startskript ``eval/run_threshold_test.sh``):
    ./eval/run_threshold_test.sh            # ohne Instruktions-Präfix
    ./eval/run_threshold_test.sh --prefix   # mit Instruktions-Präfix

Eingabe:
    eval/questions.csv  mit den Spalten ``question`` und ``type``
                        (``type``: passend, irrelevant oder grenzfall)
    data/raw/*.txt      Textausschnitte, die durchsucht werden

Ausgabe:
    eval/results_noprefix.csv oder eval/results_prefix.csv
"""

import csv
import datetime
import json
import os
import sys
import urllib.request
from pathlib import Path
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
"""Projektwurzel, ermittelt relativ zum Speicherort dieser Datei."""

OLLAMA = "http://localhost:11434"
"""Basis-URL des lokalen Ollama-Servers."""

MODEL = "qwen3-embedding:0.6b"
"""Name des Embedding-Modells in Ollama."""

PREFIX = "Given a web search query, retrieve relevant passages that answer the query: "
"""Instruktions-Präfix, das vor Suchanfragen gesetzt wird (nur mit ``--prefix``).
Dokumente bekommen kein Präfix."""

USE_PREFIX = "--prefix" in sys.argv
"""True, wenn das Skript mit ``--prefix`` aufgerufen wurde."""

OUT = ROOT / ("eval/results_prefix.csv" if USE_PREFIX else "eval/results_noprefix.csv")
"""Zieldatei für die Ergebnisse. Die Variante hängt davon ab, ob ein Präfix genutzt wird."""


def post(path, payload):
    """Sendet eine JSON-POST-Anfrage an die Ollama-API und gibt die Antwort zurück.

    Args:
        path: Pfad des API-Endpunkts ohne führenden Schrägstrich, z. B. ``"api/embed"``.
        payload: Dictionary, das als JSON-Body gesendet wird.

    Returns:
        Die geparste JSON-Antwort des Servers als Dictionary.

    Raises:
        urllib.error.URLError: Wenn der Ollama-Server nicht erreichbar ist.
    """
    req = urllib.request.Request(
        f"{OLLAMA}/{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def embed(texts):
    """Berechnet Embedding-Vektoren für eine Liste von Texten.

    Args:
        texts: Liste von Strings, die eingebettet werden sollen.

    Returns:
        NumPy-Array der Form ``(len(texts), Dimension)``. Die Vektoren sind
        nicht normiert.
    """
    return np.array(post("api/embed", {"model": MODEL, "input": texts})["embeddings"])


def normalize(a):
    """Normiert Vektoren auf die Länge 1.

    Nach der Normierung entspricht das Skalarprodukt zweier Vektoren deren
    Kosinus-Ähnlichkeit.

    Args:
        a: NumPy-Array mit Vektoren in der letzten Achse.

    Returns:
        Array gleicher Form mit normierten Vektoren.
    """
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def model_digest():
    """Liest den Digest des verwendeten Modells aus Ollama aus.

    Der Digest identifiziert die genaue Modellversion und gehört in die
    Dokumentation, damit der Test später reproduziert werden kann.

    Returns:
        Die ersten zwölf Zeichen des Digests oder ``"unknown"``, falls das
        Modell nicht gefunden wurde.
    """
    with urllib.request.urlopen(f"{OLLAMA}/api/tags") as r:
        for m in json.load(r)["models"]:
            if m["name"] == MODEL or m["model"] == MODEL:
                return m["digest"][:12]
    return "unknown"


def main():
    """Führt den Schwellenwert-Test aus.

    Ablauf:
        1. Textausschnitte aus ``data/raw/`` einlesen und einbetten.
        2. Jede Frage aus ``eval/questions.csv`` einbetten und mit allen
           Ausschnitten vergleichen.
        3. Die drei besten Treffer mit Scores, Quellen und Metadaten sammeln.
        4. Ergebnisse in die CSV-Datei schreiben.
        5. Niedrigsten passenden Score, höchsten irrelevanten Score und den
           Mittelwert der beiden ausgeben.

    Raises:
        FileNotFoundError: Wenn ``eval/questions.csv`` oder ``data/raw/`` fehlt.
    """
    snippets = sorted((ROOT / "data/raw").glob("*.txt"))
    names = [p.name for p in snippets]
    doc_vecs = normalize(embed([p.read_text(encoding="utf-8") for p in snippets]))

    results = []
    with open(ROOT / "eval/questions.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (PREFIX if USE_PREFIX else "") + row["question"]
            q_vec = normalize(embed([text]))[0]
            sims = doc_vecs @ q_vec
            top = np.argsort(-sims)[:3]
            results.append({
                "question": row["question"],
                "type": row["type"],
                "prefix": USE_PREFIX,
                "best_score": round(float(sims[top[0]]), 4),
                "score_2": round(float(sims[top[1]]), 4),
                "score_3": round(float(sims[top[2]]), 4),
                "best_source": names[top[0]],
                "top3_sources": "|".join(names[i] for i in top),
                "model": MODEL,
                "model_digest": model_digest(),
                "ollama_version": os.environ.get("OLLAMA_VERSION", "unknown"),
                "run_date": datetime.datetime.now().isoformat(timespec="seconds"),
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    relevant = [r["best_score"] for r in results if r["type"] == "passend"]
    irrelevant = [r["best_score"] for r in results if r["type"] == "irrelevant"]
    grenzfall = sorted(r["best_score"] for r in results if r["type"] == "grenzfall")

    print(f"Ergebnisse geschrieben nach {OUT.relative_to(ROOT)}")
    if relevant and irrelevant:
        print(f"Niedrigster passender Score: {min(relevant):.4f}")
        print(f"Höchster irrelevanter Score: {max(irrelevant):.4f}")
        print(f"Vorschlag Schwellenwert (Mitte): {(min(relevant) + max(irrelevant)) / 2:.4f}")

    if grenzfall:
        q = statistics.quantiles(grenzfall, n=4, method="inclusive") if len(grenzfall) > 1 else [grenzfall[0]] * 3
        print(f"Grenzfälle (n={len(grenzfall)})")
        print(f"  Minimum:  {grenzfall[0]:.4f}")
        print(f"  Q1:       {q[0]:.4f}")
        print(f"  Median:   {statistics.median(grenzfall):.4f}")
        print(f"  Q3:       {q[2]:.4f}")
        print(f"  Maximum:  {grenzfall[-1]:.4f}")
        print("  Einzelwerte:", ", ".join(f"{s:.4f}" for s in grenzfall))

if __name__ == "__main__":
    main()
