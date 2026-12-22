# 🤖 HR Policy Assistant — Local RAG-Based AI Application

An intelligent **HR Policy Assistant** built using Retrieval-Augmented Generation (RAG) that allows employees to ask questions about company HR policies and receive accurate, context-aware answers with source citations.

The application processes HR documents in PDF, DOCX, TXT, and Markdown formats, retrieves relevant information using semantic search, reranks retrieved passages, and generates grounded answers using a local LLM or Google Gemini.

Built with **Python, Streamlit, LangChain, LangGraph, Qdrant, Nomic via Ollama, CrossEncoder, and Ollama**.

---

## 📸 Application Screenshots

### 1. Application Interface

<!-- Save your screenshot as assets/screenshots/homepage.png -->

![HR Policy Assistant Homepage](assets/screenshots/homepage.png)

### 2. Document Management and Indexing

<!-- Save your screenshot as assets/screenshots/documents.png -->

![Uploaded and Indexed HR Documents](assets/screenshots/homepage.png)

### 3. HR Question Answering

<!-- Save your screenshot as assets/screenshots/chat.png -->

![HR Policy Question Answering](assets/screenshots/chat.png)

### 4. Source Citations and Response Diagnostics

<!-- Save your screenshot as assets/screenshots/diagnostics.png -->

![Response Diagnostics and Source Citations](assets/screenshots/diagnostics.png)

### 5. Local LLM Configuration

<!-- Save your screenshot as assets/screenshots/local-model.png -->

![Ollama Local Model](assets/screenshots/homepage.png)

---

## 🎯 Project Overview

Traditional HR policy documents often contain information spread across multiple PDF files, Word documents, and text files.

Employees may need to manually search through lengthy documents to find answers about:

- Annual and sick leave entitlements.
- Working hours and attendance.
- Work-from-home policies.
- Employee notice periods.
- Expense reimbursements.
- Company rules and regulations.

The HR Policy Assistant solves this problem by allowing employees to ask questions in natural language.

Instead of manually searching documents, users can ask questions such as:

- How many annual leave days are available?
- What are the standard working hours?
- What is the notice period for confirmed employees?
- How long is the lunch break?
- What documents are required for expense reimbursement?

The system retrieves relevant information from uploaded HR documents and generates answers based on the available evidence.

**The application does not train an LLM on uploaded HR documents. Instead, it retrieves relevant document passages and provides them as context to the selected language model.**

---

## ✨ Key Features

### 1. Multi-Format Document Processing

Supports uploading and processing:

- PDF
- DOCX
- TXT
- Markdown

Documents are extracted, processed, divided into smaller chunks, and prepared for semantic retrieval.

### 2. Retrieval-Augmented Generation (RAG)

Uses a RAG pipeline to generate answers grounded in company HR documents.

The system:

- Converts document chunks into vector embeddings.
- Stores embeddings in a persistent local Qdrant database.
- Converts user questions into embeddings.
- Retrieves relevant document passages.
- Reranks retrieved passages using a CrossEncoder.
- Supplies relevant context to the selected LLM.
- Generates answers with source citations.

### 3. Local LLM Support with Ollama

Supports running an LLM locally without requiring a cloud API for answer generation.

Default configuration:

- Provider: Ollama
- Model: llama3.1:8b

Benefits:

- Local inference.
- No Gemini API key required.
- No per-request cloud LLM charges.
- Ollama manages local model execution and GPU utilization.

### 4. Google Gemini Integration

The application also supports Google Gemini as an alternative answer-generation provider.

The provider is selected through environment configuration.

There is no automatic fallback between Ollama and Gemini.

### 5. Semantic Search

Uses Ollama's `nomic-embed-text` model to convert documents and questions into 768-dimensional vector embeddings.
Document chunks use the `search_document:` prefix and user questions use the `search_query:` prefix.

This allows the application to retrieve semantically related information even when the user's wording differs from the original document.

### 6. CrossEncoder Reranking

Retrieved passages are reranked using a CrossEncoder model.

This improves the relevance of the context supplied to the language model.

Default model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

### 7. Source Citations

Generated answers include source information such as:

- Document name.
- Page number.
- Supporting document passages.

This helps users verify where an answer originated.

### 8. Hallucination Prevention

The application uses relevance checks and grounded-answer instructions to reduce unsupported answers.

When sufficient evidence cannot be retrieved, the application can respond:

"I couldn't find sufficient information in the available HR policy documents to answer this question reliably."

The system is designed to prefer refusing unsupported questions over inventing company policies.

### 9. Document Lifecycle Management

Supports managing indexed documents and their retrieval eligibility.

The application maintains document metadata and active-document filtering to prevent inactive documents from being used as evidence.

### 10. Performance Monitoring

Provides response diagnostics, including:

- Selected LLM provider.
- Total response time.
- Retrieval performance logs.
- Reranking performance logs.
- Generation performance logs.

---

## 🏗️ System Architecture

The application follows a modular Retrieval-Augmented Generation architecture.

```text
                 USER
                   |
                   v
          STREAMLIT FRONTEND
                   |
                   v
          DOCUMENT MANAGEMENT
                   |
                   v
          DOCUMENT EXTRACTION
          PDF / DOCX / TXT / MD
                   |
                   v
             TEXT CHUNKING
                   |
                   v
          NOMIC VIA OLLAMA
          768-D EMBEDDINGS
                   |
                   v
           LOCAL QDRANT DB
           (Persistent Storage)


             USER QUESTION
                   |
                   v
            QUERY EMBEDDING
                   |
                   v
          QDRANT VECTOR SEARCH
                   |
                   v
          ACTIVE DOCUMENT FILTER
                   |
                   v
          CROSSENCODER RERANKER
                   |
                   v
          RELEVANT CONTEXT
                   |
                   v
             LANGGRAPH
          RETRIEVE-THEN-GENERATE
                   |
                   v
          SELECTED LLM PROVIDER
             /           \
            /             \
       OLLAMA             GEMINI
    LLAMA 3.1 8B           API
            \             /
             \           /
                   |
                   v
          GROUNDED ANSWER
                   |
                   v
          SOURCE CITATIONS
                   |
                   v
             USER RESPONSE
```

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11+ |
| Frontend | Streamlit |
| LLM Orchestration | LangChain |
| Agent Workflow | LangGraph |
| Local LLM Runtime | Ollama |
| Local LLM | llama3.1:8b |
| Cloud LLM | Google Gemini |
| Embeddings | Ollama |
| Embedding Model | nomic-embed-text (768 dimensions) |
| Vector Database | Qdrant |
| Reranking | CrossEncoder |
| Reranker Model | ms-marco-MiniLM-L-6-v2 |
| Document Processing | PDF, DOCX, TXT, Markdown |
| Testing | Pytest |

---

## 🔄 How the RAG Pipeline Works

### Step 1: Document Upload

Users upload HR policy documents through the Streamlit interface.

Supported formats include PDF, DOCX, TXT, and Markdown.

### Step 2: Text Extraction

The document processor extracts text from uploaded files.

### Step 3: Text Chunking

Extracted text is divided into smaller chunks to improve retrieval accuracy.

Default configuration:

```dotenv
CHUNK_SIZE=500
CHUNK_OVERLAP=60
```

### Step 4: Embedding Generation

Nomic through Ollama converts each text chunk into a numerical vector representation.
The text is sent with the `search_document:` task prefix.

These embeddings capture semantic information from the document.

### Step 5: Vector Storage

The generated embeddings and associated metadata are stored in a persistent local Qdrant collection.

### Step 6: Question Processing

When a user asks a question, the application converts the query with `nomic-embed-text` using the `search_query:` task prefix.
Document and query vectors are both 768 dimensions.

### Step 7: Semantic Retrieval

Qdrant searches for semantically relevant document chunks.

Only eligible active documents are considered.

### Step 8: Reranking

The CrossEncoder evaluates the retrieved passages and reranks them according to their relevance to the question.

### Step 9: Answer Generation

LangGraph coordinates the retrieval and generation workflow.

The selected LLM receives the user's question along with the retrieved document context.

### Step 10: Grounded Response

The generated answer is returned with source citations.

If sufficient supporting evidence is unavailable, the application returns a refusal instead of generating an unsupported answer.

---

## ⚙️ Installation and Setup

### Prerequisites

Before running the application, install:

1. Python 3.11 or later.
2. Git.
3. Ollama (for local LLM inference).

The default local model is:

`llama3.1:8b`

The configured embedding model is:

`nomic-embed-text`

**Note:** The setup scripts install Python dependencies and local reranker assets. They do not automatically download Ollama models.

### 1. Clone the Repository

```bash
git clone https://github.com/tejasavachare-2004/HR-RAG-WITH-GCP.git
```

Navigate into the project:

```bash
cd HR-RAG-WITH-GCP
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Run the Setup Script

```powershell
.\scripts\setup.ps1
```

This installs the required Python dependencies and prepares the local embedding and reranker assets.

### 4. Install the Ollama Model

Install Ollama separately if it is not already installed.

Pull both configured Ollama models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

Make sure Ollama is running.

Verify:

```bash
ollama list
```

### 5. Configure Environment Variables

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

The default configuration uses Ollama:

```dotenv
LLM_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_PREDICT=512
OLLAMA_NUM_GPU=0
OLLAMA_REQUEST_TIMEOUT=120

GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash

EMBEDDING_MODEL_NAME=nomic-embed-text

RERANKER_MODEL_NAME=cross-encoder/ms-marco-MiniLM-L-6-v2
```

No Gemini API key is required when Ollama is selected.

### 6. Start the Application

Run:

```powershell
.\run.ps1
```

Open your browser:

```text
http://localhost:8501
```

The HR Policy Assistant is now ready to use.

---

## 🤖 LLM Provider Configuration

The application supports two answer-generation providers.

### Option 1: Ollama (Default)

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

Advantages:

- Runs locally.
- No cloud API key required.
- No per-request Gemini API charges.
- Supports local inference.

### Option 2: Google Gemini

Configure:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
```

The application uses the provider selected in the configuration.

**Important:** Provider fallback is not automatic. If the selected provider is unavailable, the application reports the error rather than silently switching providers.

---

## 📂 Project Structure

```text
HR-RAG-WITH-GCP/
│
├── app.py
├── ingest.py
├── evaluate.py
├── run.ps1
│
├── hr_assistant/
│   ├── agent.py
│   ├── config.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── guardrails.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── pipeline.py
│   ├── processor.py
│   ├── prompts.py
│   ├── reranker.py
│   ├── semantic_cache.py
│   ├── thread_memory.py
│   ├── tools.py
│   ├── tracing.py
│   └── vector_store.py
│
├── scripts/
│   ├── setup.ps1
│   └── ingest.ps1
│
├── tests/
│   ├── test_annual_leave_retrieval.py
│   ├── test_document_lifecycle.py
│   ├── test_grounded_graph.py
│   ├── test_guardrails.py
│   ├── test_llm_providers.py
│   ├── test_model_performance.py
│   ├── test_processor.py
│   └── test_rag_components.py
│
├── assets/
│   └── screenshots/
│
├── storage/
│   ├── documents/
│   ├── processed/
│   ├── metadata/
│   ├── embeddings/
│   └── vector_db/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Local storage directories are created and populated during application usage. They are not intended to be committed to GitHub.

---

## 🧪 Testing

The project includes automated tests covering important RAG components.

Run the complete test suite:

```bash
python -m pytest -q
```

Run Python compilation checks:

```bash
python -m compileall -q hr_assistant app.py main.py ingest.py
```

Test document ingestion:

```powershell
.\scripts\ingest.ps1
```

Test coverage includes:

- Document processing.
- Annual leave retrieval.
- Document lifecycle management.
- Active-document filtering.
- Grounded LangGraph workflow.
- Safety guardrails.
- LLM provider selection.
- Model performance.
- Source citations.

---

## ⚡ Performance and Optimization

The application includes several optimizations:

- Cached Sentence Transformer instances.
- Cached CrossEncoder instances.
- Persistent local Qdrant storage.
- GPU utilization when supported by PyTorch.
- Ollama-managed model execution.
- Retrieval and reranking performance diagnostics.
- A retrieve-once, generate-once normal answer workflow.
- No LLM generation request when relevant evidence cannot be retrieved.

Actual performance depends on hardware, model size, document count, and configuration.

---

## 🔐 Security and Reliability

The project includes:

- Local safety guardrails.
- Evidence-based answer generation.
- Relevance checks before answer generation.
- Active-document filtering.
- Source citations.
- No automatic LLM provider fallback.
- Environment-based API key configuration.

**Important:** The local guardrails are basic application-level protections. They should not be treated as a replacement for a professionally managed security service or a complete enterprise HR data protection system.

For production deployment, additional authentication, authorization, encryption, audit logging, and access controls should be implemented.

---

## 📁 Local Data Storage

The application maintains its data locally.

| Directory | Purpose |
|---|---|
| `storage/documents/` | Uploaded source documents |
| `storage/processed/` | Extracted and processed document data |
| `storage/metadata/` | Document metadata and ingestion status |
| `storage/vector_db/` | Persistent local Qdrant database |
| `storage/embeddings/` | Local embedding-related assets |

These directories are excluded from Git to avoid publishing private HR documents, generated data, and local databases.

---

## 🚀 Future Improvements

Potential future enhancements include:

- More advanced hybrid retrieval.
- Improved retrieval evaluation and benchmarking.
- Multi-user authentication and authorization.
- Role-based document access.
- Better document conflict resolution.
- Expanded multilingual document support.
- Production deployment.
- More comprehensive security and audit capabilities.
- Improved conversational memory.

---

## 👨‍💻 Author

**Tejas Avachare**

GitHub: [@tejasavachare-2004](https://github.com/tejasavachare-2004)

---

## 📜 Disclaimer

This project is developed for learning, experimentation, and demonstration purposes.

The sample HR documents used for testing are fictional. The generated responses should not be considered official HR, legal, or employment advice.


## Sample Questions & Answers

Below are sample queries tested using the HR Policy Assistant to demonstrate document retrieval, answer generation, source citations, and handling of unavailable information.

### 1. Annual Leave

**Question:** How many annual leaves?

**Answer:**
According to the HR policy document, full-time employees receive **20 days of paid annual leave** for each completed calendar year. Employees can also carry forward up to **5 unused days** into the next calendar year.

*Source: `sample_hr_policy_for_rag_testing.pdf`, Page 1*

### 2. Sick Leave

**Question:** How many sick leaves?

**Answer:**
According to the HR policy document, employees receive **8 days of paid sick leave** per calendar year.

*Source: `sample_hr_policy_for_rag_testing.pdf`, Page 1*

### 3. Work From Home Policy

**Question:** What is the WFH limit?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

**Question:** What is the Work From Home limit?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

### 4. Public Holidays

**Question:** How many public holidays?

**Answer:**
According to the provided HR policy document, the company observes **10 paid public holidays** each calendar year.

*Source: `sample_hr_policy_for_rag_testing.pdf`, Page 1*

### 5. Medical Insurance

**Question:** What is the medical insurance coverage?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

**Question:** Does the company provide medical insurance?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

### 6. Business Travel

**Question:** Who approves business travel?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

### 7. Maternity Leave

**Question:** How many weeks of maternity leave are available?

**Answer:**
Eligible employees who give birth may apply for up to **26 weeks of paid maternity leave**.

*Source: `sample_hr_policy_for_rag_testing.pdf`, Page 2*

### 8. Testing Multiple Documents

**Question:** How many annual leaves?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

### 9. Casual Leave

**Question:** How many casual leaves?

**Answer:**
I couldn't find sufficient information in the available HR policy documents to answer this question reliably.

**Question:** How many casual leave?

**Answer:**
According to the HR policy document, employees are entitled to **8 days of casual leave per year**, with a maximum of **3 consecutive days at a time**.

*Source: `HR_Policy_Sample.pdf`, Page 1*

---

### What These Tests Demonstrate

- **Accurate Retrieval:** Retrieves relevant HR policy information from uploaded documents.
- **Source Citations:** Provides document names and page numbers to support generated answers.
- **Hallucination Prevention:** Avoids making up answers when the required information is unavailable.
- **Multiple Document Support:** Retrieves information from different uploaded HR policy documents.
- **Question Handling:** Handles differently phrased questions and variations in user queries.
- **Context-Aware Responses:** Generates answers based on retrieved document content rather than relying on general assumptions.