# RAG-Prototyp: Arbeitsmarktbericht Berlin-Brandenburg

Ein lokaler Prototyp für Retrieval-Augmented Generation (RAG). Er beantwortet Fragen zum Arbeitsmarktbericht der Bundesagentur für Arbeit (Regionaldirektion Berlin-Brandenburg, November 2026) ausschließlich auf Basis der hinterlegten Textausschnitte. Alle Modelle laufen lokal über Ollama, es werden keine Daten an externe Dienste gesendet.

## Status

- [x] Textausschnitte aus dem PDF extrahiert (`data/raw/`)
- [x] Embeddings über Ollama erzeugt (`src/embeddings.py`)
- [x] Kosinus-Ähnlichkeit und Top-k-Suche mit NumPy (`src/similarity.py`)
- [x] Retriever mit gecachten Embeddings und Quellenangabe (`src/retrieval.py`)
- [x] Einfacher CLI-Einstieg (`src/search.py`)
- [ ] Integration von Chroma als persistente Vektordatenbank
- [ ] Generierung der Antwort mit einem Sprachmodell
- [ ] Orchestrierung mit LangGraph inkl. Relevanzprüfung
- [ ] Evaluation mit `eval/questions.csv`
- [ ] Optionale Weboberfläche mit Streamlit

## Projektstruktur

```
.
├── data/
│   ├── raw/          # Ein .txt-Datei pro Textausschnitt
│   └── sources.md    # Quellen, URLs und Lizenzen
├── eval/
│   └── questions.csv # Testfragen mit erwarteten Quellen (geplant)
├── src/
│   ├── embeddings.py # Anbindung an Ollama
│   ├── similarity.py # Kosinus-Ähnlichkeit und Top-k
│   ├── retrieval.py  # Laden der Chunks und Retriever-Klasse
│   └── search.py     # CLI-Einstieg
├── pyproject.toml
└── README.md
```

## Voraussetzungen

- Python 3.13 oder neuer
- [uv](https://docs.astral.sh/uv/) zur Verwaltung der Abhängigkeiten
- [Ollama](https://ollama.com/) mit dem Embedding-Modell:

```bash
ollama pull qwen3-embedding:0.6b
```

Getestet auf Debian mit 16 GB RAM ohne dedizierte GPU.

## Installation

```bash
uv sync
```

## Verwendung

Ollama muss im Hintergrund laufen. Danach:

```bash
uv run python -m src.search
```

Das Programm lädt die Textausschnitte, berechnet ihre Embeddings und fragt nach einer Frage. Ausgegeben werden die drei ähnlichsten Ausschnitte mit Score und Quelle.

## Geplante Architektur

| Komponente   | Technologie                     |
|--------------|---------------------------------|
| Embeddings   | `qwen3-embedding:0.6b` via Ollama |
| Generierung  | `ministral-3:3b` via Ollama     |
| Vektorsuche  | NumPy, später Chroma            |
| Orchestrierung | LangGraph (geplant)           |

## Quellen

Die Textausschnitte stammen aus dem Arbeitsmarktbericht Berlin-Brandenburg, November 2026, der Bundesagentur für Arbeit (Pressemitteilung Nr. 24/2026). Details zu Lizenz und Abruf stehen in `data/sources.md`.
