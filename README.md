# NewsLens

NewsLens ist ein lokales RAG-Projekt zur Recherche in deutschsprachigen Nachrichtenartikeln. Das Projekt kombiniert semantische Suche mit einer KI-generierten Antwort und einer einfachen Streamlit-Oberfläche.

## Projektteile

- `newslens.ipynb`: Vergleich von TF-IDF, multilingual-MiniLM und multilingual-E5
- `learning.ipynb`: Lernprototyp für Chunking, Embeddings und Retrieval
- `rag_demo.ipynb`: RAG-Demo mit lokaler Ollama-Integration
- `src/`: Datenvorbereitung, Embeddings, Retrieval und RAG-Pipeline
- `app.py`: Streamlit-Weboberfläche
- `Dockerfile`: Containerisierung der FastAPI-Anwendung

## Ergebnisse

| Methode | Macro-F1 | Precision@5 |
|---|---:|---:|
| TF-IDF | 0.648 | 0.441 |
| MiniLM | 0.734 | 0.609 |
| E5 | 0.615 | 0.652 |

## Voraussetzungen

- Python 3.12 oder neuer
- Docker Desktop
- Ollama mit dem Modell `qwen3:8b`

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Ollama-Modell

```bash
ollama pull qwen3:8b
ollama serve
```

## Anwendung starten

API mit Docker:

```bash
docker build -t newslens-api .
docker run --rm -p 8001:8000 --add-host=host.docker.internal:host-gateway newslens-api
```

Streamlit-Oberfläche:

```bash
python -m streamlit run app.py
```

Die Oberfläche läuft unter `http://localhost:8501`. Die API stellt unter `http://localhost:8001` einen `/health`- und `/ask`-Endpunkt bereit.

## Tests

```bash
.venv/bin/python -m pytest tests/test_data.py -v
```

## Daten

Verwendet wird der Datensatz [10kGNAD](https://huggingface.co/datasets/community-datasets/gnad10) mit deutschsprachigen Nachrichtenartikeln.
