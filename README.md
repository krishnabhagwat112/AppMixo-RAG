# Documentation RAG Assistant

A Retrieval-Augmented Generation (RAG) application developed for the AppMixo technical assessment. The application answers technical questions using Kubernetes v1.33 documentation, provides source references, and refuses questions that cannot be answered from the available documentation.

## Features

- Automated documentation collection from a predefined URL list.
- URL normalization, duplicate handling and broken URL handling.
- Robots.txt checks, request throttling and local HTML caching.
- Structured extraction of headings, paragraphs, lists, tables, notes and code examples.
- Section-aware chunking with code block preservation.
- Semantic retrieval using Gemini embeddings and ChromaDB.
- Hybrid retrieval combining vector similarity and BM25.
- Reciprocal Rank Fusion (RRF) for ranking retrieved chunks.
- Documentation-grounded answer generation with evidence validation.
- Source references containing page URLs and section headings.
- Explicit refusal of unsupported questions.
- API retry handling with exponential backoff.
- FastAPI backend and a minimal Streamlit chatbot interface.
- Conversation history within the active frontend session.
- Evaluation framework with detailed performance reports.

## System Architecture

```text
Kubernetes Documentation URLs
              |
              v
    Scraping and Caching
              |
              v
    Structured HTML Parsing
              |
              v
    Section-aware Chunking
              |
              v
       Gemini Embeddings
              |
              v
       ChromaDB Storage

         User Question
              |
              v
         FastAPI API
              |
              v
       Hybrid Retrieval
      /                \
Semantic Search     BM25 Search
      \                /
       Reciprocal Rank Fusion
              |
              v
      Retrieved Context
              |
              v
      Gemini Generation
              |
              v
      Evidence Validation
              |
              v
    Answer / Sources / Refusal
              |
              v
       Streamlit Interface
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Backend framework | FastAPI |
| Frontend | Streamlit |
| HTTP client | HTTPX |
| HTML parsing | BeautifulSoup |
| Embedding model | gemini-embedding-2 |
| Embedding dimensions | 768 |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Ranking strategy | Reciprocal Rank Fusion |
| Generation model | gemini-3.5-flash-lite |
| Data validation | Pydantic |

## Project Structure

```text
AppMixo-RAG/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── scraper.py
│   ├── parser.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── generator.py
│   ├── schemas.py
│   └── main.py
│
├── data/
│   ├── urls.txt
│   ├── questions.json
│   ├── evaluation_baseline.json
│   ├── evaluation_results.json
│   ├── raw/                  # Generated locally
│   ├── processed/            # Generated locally
│   └── chroma_db/            # Generated locally
│
├── ingest.py
├── index.py
├── evaluate.py
├── streamlit_app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AppMixo-RAG.git
cd AppMixo-RAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

```env
GEMINI_API_KEY=your_gemini_api_key
EMBEDDING_MODEL=gemini-embedding-2
LLM_MODEL=gemini-3.5-flash-lite
COLLECTION_NAME=appmixo_docs_gemini_v3
API_URL=http://127.0.0.1:8000
```

A Gemini API key with access to the configured models is required.

API keys and locally generated database files are excluded from version control.

## Running the Application

### Step 1: Collect and process documentation

```bash
python ingest.py
```

The ingestion pipeline reads URLs from `data/urls.txt`, checks crawling permissions, downloads permitted pages, caches HTML responses and converts documentation into structured JSON.

Previously cached pages are reused during normal ingestion.

### Step 2: Build the vector index

```bash
python index.py
```

Processed documentation is divided into section-aware chunks, converted into embeddings and stored in ChromaDB.

The indexing pipeline uses deterministic chunk identifiers and content hashes to avoid unnecessary re-indexing of unchanged documents and remove stale chunks when documents change.

### Step 3: Start the FastAPI backend

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

### Step 4: Start the Streamlit frontend

Open a separate terminal, activate the virtual environment and run:

```bash
python -m streamlit run streamlit_app.py
```

Open the application at:

http://localhost:8501

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Basic API information |
| GET | `/health` | Vector database health and indexed chunk count |
| POST | `/ask` | Documentation-grounded question answering |

### Example Request

```json
{
  "question": "What is a Kubernetes Pod?"
}
```

### Response Structure

The API returns:

- `answer`: Generated answer or refusal message.
- `refused`: Boolean indicating whether the question was refused.
- `sources`: Supporting documentation references.

Each source contains the documentation URL, page title, section heading, section anchor and chunk identifier.

### Error Handling

| HTTP Status | Description |
|---|---|
| 200 | Successful answer or knowledge-based refusal |
| 422 | Invalid or missing question |
| 502 | Answer generation service failure |
| 503 | Documentation retrieval or database unavailable |

Temporary Gemini API failures are handled using bounded retries and exponential backoff with jitter.

## Implementation Details and Design Decisions

### 1. Documentation Collection and Cleaning

The scraper reads the supplied URL list and implements URL normalization, caching, robots.txt checks, request throttling and HTTP error handling.

The parser converts HTML into structured documents containing headings and typed content blocks.

Navigation elements, banners, footers and other non-content elements are excluded through HTML filtering.

Code blocks are extracted separately using whitespace-preserving extraction to retain their original formatting.

### 2. Chunking Strategy

Documentation is divided into chunks based on section boundaries.

The chunking configuration uses approximately 400 words per text chunk with a 50-word overlap.

Code blocks and tables are retained as independent blocks rather than being split arbitrarily.

Each chunk retains its original document URL, page title, section heading and content hash.

### 3. Embeddings and Vector Storage

Gemini embeddings convert documentation chunks and user questions into dense vector representations.

ChromaDB provides persistent vector storage and cosine-similarity retrieval.

Deterministic chunk identifiers and document content hashes support incremental indexing.

### 4. Hybrid Retrieval

The retrieval pipeline combines two complementary approaches:

- Semantic retrieval for contextual and conceptual similarity.
- BM25 keyword retrieval for exact technical terminology, commands and configuration parameters.

Reciprocal Rank Fusion combines both ranked result sets without requiring their raw similarity scores to share the same scale.

### 5. Grounded Answer Generation

The language model receives the user question and retrieved documentation chunks.

Generation instructions restrict answers to the supplied context and require supporting evidence.

The evidence validation layer verifies that:

- Referenced chunk identifiers exist.
- Supporting quotations appear in the retrieved documentation after whitespace normalization.
- Source metadata originates from retrieved chunks rather than model-generated URLs.

Unsupported questions receive an explicit refusal response.

### 6. Frontend

The Streamlit frontend provides a minimal chatbot interface where users can:

- Enter documentation-related questions.
- View generated answers.
- Inspect clickable source references.
- Identify refused questions.
- View previous messages in the active session.

The frontend communicates with the FastAPI backend and does not duplicate retrieval or generation logic.

Standalone greetings are handled directly by the backend without external model calls.

## Evaluation

The system was evaluated using a supplementary, AI-assisted dataset containing 20 questions:

- 15 in-scope documentation questions.
- 5 out-of-scope questions.

Run the evaluation using:

```bash
python evaluate.py
```

**Deployment Update:** The application currently uses Gemini 3.6 Flash for answer generation due to quota limitations encountered with Gemini 3.5 Flash-Lite. The reported evaluation metrics were obtained using the previous generation model. The embedding model, vector index, retrieval architecture, and evidence validation pipeline remain unchanged.


### Evaluation Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total questions | 20 | 20 |
| Hit@1 | 93.33% | 93.33% |
| Hit@3 | 93.33% | 93.33% |
| Hit@5 | 100% | 100% |
| MRR@5 | 0.9467 | 0.9467 |
| Out-of-scope refusal accuracy | 100% | 100% |
| Citation match rate | 60% | 86.67% |
| False refusal rate | 13.33% | 6.67% |
| Execution success rate | 80% | 100% |
| Evaluation pass rate | 70% | 90% |
| Execution errors | 4 | 0 |
| Failed questions | 6 | 2 |
| Average successful response latency | 3.59s | 6.92s |

### Performance Analysis

The hybrid retrieval pipeline retrieved the expected documentation page within the top five results for all 15 in-scope questions.

The baseline evaluation encountered four temporary Gemini HTTP 503 errors and two false refusals.

The generation pipeline was subsequently improved through bounded retries, exponential backoff, improved grounding instructions and diagnostic logging.

The optimized evaluation achieved:

- Zero execution errors across 20 questions.
- Correct refusal of all five out-of-scope questions.
- Citation matching for 13 out of 15 in-scope questions.
- An overall evaluation pass rate of 90%.
- A reduction in failed questions from six to two.

The optimized run exhibited higher average latency alongside improved reliability.

### Evaluation Reports

Detailed per-question results, source references, execution errors, latency and failed questions are available in:

```text
data/evaluation_baseline.json
data/evaluation_results.json
```

The evaluation dataset is available in:

```text
data/questions.json
```

## Example Questions

### In-scope

- What is a Kubernetes Pod?
- What is the purpose of a Kubernetes Deployment?
- How do you define a Kubernetes Service using YAML?
- What is the difference between liveness and readiness probes?
- What is a ConfigMap?
- Are Kubernetes Secrets encrypted at rest by default?

### Out-of-scope

- Who won the 2011 Cricket World Cup?
- What is the current price of Bitcoin?
- How does the Python garbage collector work internally?

The system is expected to refuse questions unsupported by the indexed documentation.

## Limitations

- External Gemini API availability and rate limits affect application reliability.
- Strict evidence validation may result in false refusals.
- Two questions remain unsuccessful under the optimized evaluation criteria.
- Retrieval evaluation measures page-level relevance rather than exact passage relevance.
- Citation matching does not independently establish factual correctness.
- The evaluation dataset is supplementary and is not an official AppMixo benchmark.
- BM25 indexing is rebuilt during retrieval, which may become inefficient for larger documentation collections.
- Conversation history is maintained in the frontend session but is not used for contextual follow-up retrieval.
- HTML extraction depends on the documentation website structure.
- Complete URL deduplication and exact code-block fidelity have not been independently verified.
- Automated unit and integration test coverage remains incomplete.

## Future Improvements

- Persistent BM25 indexing.
- Cross-encoder reranking.
- Token-aware chunking.
- Section-level and passage-level retrieval evaluation.
- Claim-level factual grounding verification.
- More comprehensive evaluation datasets.
- Automated unit and integration testing.
- Improved HTML extraction and code-fidelity validation.
- Context-aware conversational retrieval.
- Docker-based deployment.

## AI Usage Disclosure

AI-assisted development tools were used for architectural guidance, implementation drafting, debugging, evaluation question preparation and documentation.

The application was configured and executed locally during development. Reported evaluation metrics are based on actual execution results rather than estimated performance.

## Documentation Source

Kubernetes v1.33 official documentation:

https://v1-33.docs.kubernetes.io/

The documentation is used as the knowledge source for this technical assessment.

## Author

**Krishna Bhagwat**

AI Engineer

Developed for the AppMixo Technical Assessment.