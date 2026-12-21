# HR Policy Assistant

HR policy RAG assistant for PDF, DOCX, TXT, and Markdown documents. It keeps
local Sentence Transformers embeddings, persistent local Qdrant, CrossEncoder
reranking, active-document filtering, source citations, and LangGraph workflow.
Answer generation can use local Ollama/Qwen or the configured Gemini provider.

## Start locally

Requirements: Windows 10/11, Python 3.11+, Ollama for the default local provider.
The configured Ollama model is `qwen2.5:3b`; the setup script does not download
LLM models.

```powershell
.\scripts\setup.ps1
.\run.ps1
```

Open `http://localhost:8501`, upload HR documents, and chat. The application
checks that Ollama responds and the configured model is installed. It never
falls back to Gemini automatically.

## Architecture

```text
Streamlit
  -> local filesystem documents and active metadata
  -> PDF/DOCX/TXT/MD extraction and chunking
  -> cached Sentence Transformers embeddings
  -> persistent local Qdrant with active-document filters
  -> local CrossEncoder reranking
  -> LangGraph retrieve-then-generate workflow
  -> one selected provider: Ollama/Qwen or Gemini
  -> grounded, cited answer (or refusal when evidence is unavailable)
```

The normal answer route retrieves once, then generates once. When no relevant
evidence is retrieved, it returns the configured refusal without making an LLM
request. The deterministic local guardrail is not equivalent to a managed
cloud safety service.

## Provider selection

Copy `.env.example` to `.env`. Defaults:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_PREDICT=512
OLLAMA_REQUEST_TIMEOUT=120
```

No Gemini key is needed for Ollama. Ollama must be running and the configured
model must already be installed. If it is missing, install it yourself with
`ollama pull qwen2.5:3b`; setup does not download it.

To select Gemini instead, set `LLM_PROVIDER=gemini` and provide
`GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`. The provider is chosen from
configuration; there is no implicit provider fallback. Credentials are not
printed or shown in the UI.

## Performance and diagnostics

Embedding and CrossEncoder objects are process-cached. They use CUDA when
PyTorch detects an available GPU; Ollama manages its own GPU placement. The
normal request logs embedding, Qdrant, reranking, model-generation, and total
response durations. The chat UI also shows provider and total response time.

Ollama calls use `OLLAMA_REQUEST_TIMEOUT`. Gemini uses
`GEMINI_REQUEST_TIMEOUT_SECONDS`. Both model calls have automatic retries
disabled by default to avoid long hidden retry loops.

## Commands

```powershell
.\scripts\setup.ps1       # install Python dependencies and local embedding/reranker assets
.\scripts\ingest.ps1      # synchronize active local documents into Qdrant
.\run.ps1                 # check provider/model and start Streamlit
python -m compileall -q hr_assistant app.py main.py ingest.py
python -m pytest -q
```

## Other configuration

- `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`: local model identifiers
- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K_RESULTS`, `RERANK_CANDIDATE_K`
- `RELEVANCE_THRESHOLD`, `MAX_UPLOAD_MB`, `GUARDRAIL_PROVIDER`
- `STORAGE_DIR`, `DOCUMENTS_DIR`, `PROCESSED_DIR`, `METADATA_DIR`, `VECTOR_DB_DIR`

`.env` is ignored by Git. No GCP project, cloud bucket, Qdrant Cloud, Groq,
OpenRouter, or external embedding/reranking API is required.

## Local data paths

- `storage/documents`: active uploaded source files
- `storage/processed`: extracted text records
- `storage/metadata`: document index and ingestion status
- `storage/vector_db`: persistent Qdrant
- `storage/embeddings`: model/cache data

Tests mock model-provider requests and cover document processing, active
filtering, vector lifecycle, grounded workflow, provider selection, timeout
configuration, and citations.
