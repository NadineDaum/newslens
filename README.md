# NewsLens

## 1. Overview

NewsLens is a local retrieval-augmented generation (RAG) prototype for exploring German-language news articles. It combines semantic retrieval with a locally hosted language model to support archival research and source-based question answering.

The project addresses three practical problems:

- finding relevant passages in a large collection of news articles;
- grounding generated answers in retrieved source passages; and
- making the retrieval, generation, evaluation and limitations of an AI-assisted research tool inspectable.

## 2. Architecture

The application uses the following workflow:

1. News articles are loaded from the 10kGNAD dataset and filtered for the labour-market topic.
2. Articles are divided into overlapping text passages.
3. Passage and user-query embeddings are created with multilingual-E5.
4. Cosine similarity retrieves the most relevant passages.
5. The FastAPI application sends the question and source passages to a locally running Ollama model.
6. The language model generates an answer in German and cites the retrieved source IDs.
7. Streamlit provides the user interface and displays the answer and source passages.

```text
Streamlit UI
    |
    v
FastAPI /ask endpoint
    |
    v
NewsLens RAG pipeline
    |
    +--> Article chunks
    +--> E5 embeddings
    +--> Cosine similarity retrieval
    |
    v
Ollama / Qwen3
    |
    v
Source-grounded answer
```

Relevant implementation areas:

- `src/data.py`: dataset loading and text chunking;
- `src/embeddings.py`: embedding model setup and vector generation;
- `src/retrieval.py`: semantic retrieval;
- `src/generation.py`: prompt construction and Ollama requests;
- `src/pipeline.py`: orchestration of the RAG pipeline;
- `src/api.py`: REST API;
- `app.py`: Streamlit interface.

## 3. Tech Stack

| Technology | Use |
|---|---|
| Python | Main implementation language |
| Hugging Face Datasets | Loading the 10kGNAD news dataset |
| Pandas and NumPy | Data processing and numerical structures |
| Sentence Transformers | Generating multilingual text embeddings |
| PyTorch | Running the embedding model |
| multilingual-E5-small | Semantic document and query representations |
| scikit-learn | Cosine similarity |
| Ollama / Qwen3:8b | Local answer generation |
| FastAPI | REST API and pipeline lifecycle |
| Uvicorn | Serving the API |
| Streamlit | User interface |
| Docker | API containerization |
| pytest | Unit testing |
| GitHub Actions | Continuous integration |

## 4. Installation & Usage

### Local environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start Ollama and download the required model:

```bash
ollama pull qwen3:8b
ollama serve
```

Start the API:

```bash
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Start the Streamlit interface in a separate terminal:

```bash
.venv/bin/python -m streamlit run app.py
```

Open `http://localhost:8501`.

The API health endpoint is available at:

```text
http://127.0.0.1:8001/health
```

For a locally started API, replace port `8001` with `8000`.

### Docker

```bash
docker build -t newslens-api .
docker run --rm -p 8001:8000 \
  --add-host=host.docker.internal:host-gateway \
  newslens-api
```

Docker containerizes the API. Ollama should remain available on the host system.

## 5. Evaluation

The main text-comparison experiment evaluates three representations:

- TF-IDF;
- multilingual-MiniLM; and
- multilingual-E5.

Topic classification was measured with Macro-F1. Semantic retrieval was measured with category-based Precision@5, using the same category as a practical relevance proxy.

| Method | Macro-F1 | Precision@5 |
|---|---:|---:|
| TF-IDF | 0.648 | 0.441 |
| MiniLM | 0.734 | 0.609 |
| E5 | 0.615 | 0.652 |

MiniLM achieved the highest Macro-F1, while E5 achieved the highest retrieval Precision@5. These results show that model selection is task-dependent.

The RAG application was additionally evaluated through human review of generated answers and sources. Retrieval quality and answer quality should be treated as separate evaluation dimensions.

## 6. Testing & CI

Unit tests cover:

- article chunk creation and overlap;
- semantic retrieval ranking and invalid parameters;
- prompt construction and source-context insertion.

Run the tests locally:

```bash
.venv/bin/python -m pytest tests/test_data.py tests/test_retrieval.py tests/test_generation.py -v
```

GitHub Actions executes automated checks using `.github/workflows/ci.yml`. CI should install project dependencies, run the test suite and report failures before changes are merged.

## 7. Limitations

- The retrieval sample is limited to one news dataset and a small topic-filtered subset.
- The data consists of historical articles and does not represent the current news environment.
- Chunk overlap and embedding-token limits can remove or truncate context.
- Semantic similarity is not automatically the same as editorial relevance.
- Category labels are only proxies for retrieval relevance.
- The local language model can misinterpret documents or produce unsupported conclusions.
- Human verification remains necessary for every generated answer.
- A small number of evaluation cases does not demonstrate universal RAG superiority.
- Docker, Ollama and the external network host must be configured consistently.

## 8. Data & AI Transparency

### Data source

NewsLens uses the [10kGNAD dataset](https://huggingface.co/datasets/community-datasets/gnad10), originally derived from the DER STANDARD corpus. The original project and licence terms should be reviewed before redistribution or commercial use.

### AI-generated content

Answers are generated locally with an Ollama-hosted language model. The system shows retrieved source IDs, but users must still compare answers with the original passages.

Generated answers should not be presented as independently verified facts. They are exploratory editorial assistance and remain subject to human review.

### AI assistance

AI tools were used to support project planning, code generation, documentation and result interpretation. Implementation decisions and experimental outputs were reviewed and executed locally by the project author.

## Repository Structure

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
└── README.md
```
