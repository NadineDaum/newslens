# NewsLens

## 1. Überblick

NewsLens ist ein lokales Retrieval-Augmented-Generation-Projekt (RAG) zur Recherche in deutschsprachigen Nachrichtenartikeln. Das Projekt verbindet semantische Suche mit einem lokal betriebenen Sprachmodell und unterstützt quellenbasierte Recherchefragen.

Das Projekt adressiert drei praktische Probleme:

- relevante Textpassagen in einer größeren Sammlung von Nachrichtenartikeln zu finden;
- erzeugte Antworten an abgerufene Quellen zu verankern; und
- Retrieval, Generierung, Evaluation und Grenzen eines KI-gestützten Recherchewerkzeugs nachvollziehbar darzustellen.

## 2. Architektur

Die Anwendung folgt diesem Ablauf:

1. Nachrichtenartikel werden aus dem Datensatz 10kGNAD geladen und nach arbeitsmarktbezogenen Artikeln gefiltert.
2. Artikel werden in überlappende Textpassagen zerlegt.
3. Passage- und Nutzerfragen werden mit multilingual-E5 als Embeddings dargestellt.
4. Cosine Similarity findet die relevantesten Passagen.
5. Die FastAPI-Anwendung übergibt Frage und Quellenpassagen an ein lokal betriebenes Ollama-Modell.
6. Das Sprachmodell erzeugt eine deutschsprachige Antwort und nennt die abgerufenen Quellen-IDs.
7. Streamlit stellt die Benutzeroberfläche bereit und zeigt Antwort sowie Quellenpassagen an.

```text
Streamlit-Oberfläche
    |
    v
FastAPI-Endpunkt /ask
    |
    v
NewsLens-RAG-Pipeline
    |
    +--> Artikel-Chunks
    +--> E5-Embeddings
    +--> Cosine-Similarity-Retrieval
    |
    v
Ollama / Qwen3
    |
    v
Quellenbasierte Antwort
```

Wichtige Implementierungsbereiche:

- `src/data.py`: Laden des Datensatzes und Text-Chunking;
- `src/embeddings.py`: Einrichtung des Embedding-Modells und Erzeugung der Vektoren;
- `src/retrieval.py`: semantische Suche;
- `src/generation.py`: Prompt-Erstellung und Ollama-Anfragen;
- `src/pipeline.py`: Orchestrierung der RAG-Pipeline;
- `src/api.py`: REST-API;
- `app.py`: Streamlit-Oberfläche.

## 3. Technologie-Stack

| Technologie | Einsatz |
|---|---|
| Python | Hauptimplementierungssprache |
| Hugging Face Datasets | Laden des 10kGNAD-Datensatzes |
| Pandas und NumPy | Datenverarbeitung und numerische Strukturen |
| Sentence Transformers | Erzeugung multilingualer Text-Embeddings |
| PyTorch | Ausführung des Embedding-Modells |
| multilingual-E5-small | Semantische Dokument- und Fragevektoren |
| scikit-learn | Cosine Similarity |
| Ollama / Qwen3:8b | Lokale Antwortgenerierung |
| FastAPI | REST-API und Pipeline-Lebenszyklus |
| Uvicorn | Bereitstellung der API |
| Streamlit | Benutzeroberfläche |
| Docker | API-Containerisierung |
| pytest | Unit-Tests |
| GitHub Actions | Continuous Integration |

## 4. Installation und Nutzung

### Lokaler Betrieb ohne Docker

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

ollama pull qwen3:8b
ollama serve
```

In einem zweiten Terminal wird die API auf Port 8000 gestartet:

```bash
source .venv/bin/activate
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In einem weiteren Terminal wird Streamlit mit der lokalen API-Adresse gestartet:

```bash
source .venv/bin/activate
NEWSLENS_API_URL=http://127.0.0.1:8000/ask \
.venv/bin/python -m streamlit run app.py
```

Die Oberfläche ist unter `http://localhost:8501` erreichbar. Der lokale API-Health-Endpunkt lautet:

```text
http://127.0.0.1:8000/health
```

Bei dieser Variante laufen Ollama und FastAPI auf dem Host-System. Die Standardadresse `OLLAMA_URL` in `src/generation.py` ist daher `http://127.0.0.1:11434/api/chat`.

### Docker-API mit Ollama auf dem Host

Docker-Image erstellen:

```bash
docker build -t newslens-api .
```

Den Container mit lokal gebundenem Port 8001 starten:

```bash
docker run --rm \
  -p 127.0.0.1:8001:8000 \
  --add-host=host.docker.internal:host-gateway \
  -e OLLAMA_URL=http://host.docker.internal:11434/api/chat \
  -v newslens-huggingface:/home/appuser/.cache/huggingface \
  newslens-api
```

Das Dockerfile setzt `HF_HOME=/home/appuser/.cache/huggingface`. Das benannte Volume bewahrt heruntergeladene Hugging-Face-Modelle zwischen Containerstarts.

Streamlit mit der Docker-API-Adresse starten:

```bash
source .venv/bin/activate
NEWSLENS_API_URL=http://127.0.0.1:8001/ask \
.venv/bin/python -m streamlit run app.py
```

Die Oberfläche ist unter `http://localhost:8501` erreichbar. Der Docker-API-Health-Endpunkt lautet:

```text
http://127.0.0.1:8001/health
```

Ollama muss auf dem Host-System weiterhin auf Port 11434 laufen. Der Container kann `127.0.0.1` nicht direkt als Ollama-Adresse verwenden; deshalb wird `host.docker.internal` eingesetzt.

## 5. Evaluation

### Experiment mit Textrepräsentationen

Das Hauptvergleichsexperiment untersucht drei Repräsentationen:

- TF-IDF;
- multilingual-MiniLM; und
- multilingual-E5.

Die Ressortklassifikation wurde mit Macro-F1 gemessen. Die semantische Suche wurde mit kategoriebasierter Precision@5 bewertet, wobei die Artikelkategorie als praktischer Relevanzproxy verwendet wurde.

| Methode | Macro-F1 | Precision@5 |
|---|---:|---:|
| TF-IDF | 0.648 | 0.441 |
| MiniLM | 0.734 | 0.609 |
| E5 | 0.615 | 0.652 |

MiniLM erzielte den höchsten Macro-F1-Wert, E5 den höchsten Precision@5-Wert für die Suche. Die Ergebnisse zeigen, dass die Modellwahl aufgabenspezifisch ist.

### RAG-Evaluation

Die RAG-Evaluation basiert auf `data/newslens_ground_truth.csv` sowie auf menschlich überprüften Antwort- und Faithfulness-Bewertungen. Die Ground Truth enthält **10 Fragen**:

- 8 beantwortbare Fragen; und
- 2 Fragen, bei denen eine bewusste Enthaltung erforderlich ist.

Ground-Truth-Antworten und bekannte Quellen-IDs stehen in `data/newslens_ground_truth.csv`. V1-Antwortbewertungen befinden sich in `data/newslens_answer_review.csv`, V2-Bewertungen in `data/newslens_v2_review.csv` und detaillierte Faithfulness-Anmerkungen in `data/newslens_faithfulness_review.csv`.

Dieselben zehn Entwicklungsfragen wurden verwendet, um beide Prompt-Versionen zu verbessern. Sie stellen daher eine Entwicklungsstichprobe dar und **keinen unabhängigen Testdatensatz**. Die menschlichen Entscheidungen wurden im Projektchat bestätigt. Der Review-Prozess verwendete KI-gestützte Entwürfe und keine unabhängige Zweitannotation.

Die ausgewerteten Metriken sind:

- **Hit@1:** die bekannte relevante Quelle steht auf Platz eins;
- **Hit@3:** die bekannte relevante Quelle steht innerhalb der drei höchsten Treffer;
- **Answer Correctness:** die erzeugte Antwort enthält die erwartete Kernaussage;
- **Faithfulness:** die Antwort wird von den abgerufenen und betrachteten Quellen gestützt;
- **Citation Validity:** die Zitate verweisen auf gültige abgerufene Quellen-IDs;
- **Abstention:** das Modell lehnt eine nicht quellenbasierte Beantwortung korrekt ab.

Der Prompt-Vergleich in `results/rag_prompt_comparison.csv` enthält folgende Werte:

| Metrik | V1 | V2 | Unterschied |
|---|---:|---:|---:|
| Hit@3 | 8/8 = 1.00 | 8/8 = 1.00 | 0.00 |
| Hit@1 | 6/8 = 0.75 | 6/8 = 0.75 | 0.00 |
| Answer Correctness | 8/10 = 0.80 | 9/10 = 0.90 | +0.10 |
| Faithfulness answerable | 6/8 = 0.75 | 6/8 = 0.75 | 0.00 |
| Citation Validity | 9/9 = 1.00 | 8/8 = 1.00 | 0.00 |
| Abstention | 1/2 = 0.50 | 2/2 = 1.00 | +0.50 |

Die Nenner unterscheiden die Evaluationsbereiche: Hit@1 und Hit@3 verwenden acht beantwortbare Fragen mit bekannten relevanten Quellen; Answer Correctness verwendet alle zehn Fragen; Faithfulness wird für die acht beantwortbaren Fälle im Review-Bereich berichtet; Citation Validity verwendet die überprüften zitierten Antworten; Abstention verwendet die zwei Fragen, die ausdrücklich als nicht beantwortbar markiert sind.

Prompt V2 verbesserte die Answer Correctness von 8/10 auf 9/10 und die Abstention von 1/2 auf 2/2. Retrieval und Citation Validity änderten sich nicht; die dokumentierte strenge Faithfulness blieb bei 6/8.

### Experimentelle Agent-Erweiterung

`notebooks/agent_learning.ipynb` demonstriert einen experimentellen Agent-Prototypen mit:

- Tool Calling;
- einem Agent Loop mit begrenzter Schrittanzahl;
- SQL-Zugriff auf Evaluationsdaten;
- einem Retrieval-Werkzeug über `search_articles`;
- redaktionellen Systemanweisungen und Tool-Guardrails.

Beobachtete Schwächen sind fehlende oder falsch formatierte Quellenangaben, übersprungenes Retrieval für Fragen, die das Archiv-Werkzeug benötigen sollten, sowie unzureichende Abstention. Der Agent ist kein Bestandteil der produktiven API und wurde nicht als umfassendes oder unabhängiges System evaluiert.

Einige Agent-Reviews sind ausdrücklich KI-gestützte qualitative Einschätzungen. Sie sind vorläufig und dürfen nicht als unabhängige menschliche Bewertungen oder etablierte Modellleistung interpretiert werden.

## 6. Tests

Unit Tests prüfen:

- das Erzeugen und Überlappen von Artikel-Chunks;
- das Ranking semantischer Suche und ungültige Parameter;
- die Prompt-Erstellung und die Einbindung von Quellenkontext;
- leere Pipeline-Fragen und Ollama-Verbindungsfehler;
- API-Eingabegrenzen und HTTP-503-Generierungsfehler.

Die Tests lokal ausführen:

```bash
.venv/bin/python -m pytest -v
```

GitHub Actions führt automatisierte Prüfungen über `.github/workflows/ci.yml` aus. CI sollte Abhängigkeiten installieren, die Testsuite ausführen und Fehler vor dem Zusammenführen melden.

## 7. Limitationen

- Die Retrieval-Stichprobe basiert auf einem einzelnen Nachrichtendatensatz und einer kleinen themengefilterten Teilmenge.
- Die Daten bestehen aus historischen Artikeln und bilden keine aktuelle Nachrichtenlage ab.
- Chunk-Overlap und Embedding-Tokenlimits können Kontext entfernen oder abschneiden.
- Semantische Ähnlichkeit ist nicht automatisch redaktionelle Relevanz.
- Kategorien sind nur Relevanz-Proxys für die Suche.
- Das lokale Sprachmodell kann Dokumente falsch interpretieren oder nicht gestützte Schlussfolgerungen erzeugen.
- Für jede generierte Antwort bleibt menschliche Kontrolle notwendig.
- Eine kleine Anzahl Evaluationsfälle zeigt keine universelle Überlegenheit von RAG.
- Docker, Ollama und der externe Netzwerk-Host müssen konsistent konfiguriert sein.

## 8. Daten- und KI-Transparenz

### Datenquelle

NewsLens verwendet den [10kGNAD-Datensatz](https://huggingface.co/datasets/community-datasets/gnad10), der aus dem DER-STANDARD-Korpus hervorgegangen ist. Das ursprüngliche Projekt und die Lizenzbedingungen sollten vor Weiterverwendung oder kommerzieller Nutzung geprüft werden.

### KI-generierte Inhalte

Antworten werden lokal mit einem Ollama-basierten Sprachmodell erzeugt. Das System zeigt abgerufene Quellen-IDs, dennoch müssen Nutzer Aussagen mit den Originalpassagen vergleichen.

Generierte Antworten dürfen nicht als unabhängig verifizierte Fakten dargestellt werden. Sie dienen als explorative redaktionelle Unterstützung und bleiben menschlicher Prüfung unterworfen.

### KI-Unterstützung

KI-Werkzeuge unterstützten Projektplanung, Codegenerierung, Dokumentation und Ergebnisinterpretation. Implementierungsentscheidungen und experimentelle Ergebnisse wurden lokal vom Projektautor geprüft und ausgeführt.

## Repository-Struktur

```text
newslens/
├── .github/workflows/ci.yml
├── src/
├── tests/
├── notebooks/
├── data/
├── results/
├── docs/
├── app.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-docker.txt
└── README.md
```
