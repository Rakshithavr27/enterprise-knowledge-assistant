# Enterprise Knowledge Assistant (RAG System)

A production-quality Enterprise Knowledge Assistant RAG (Retrieval-Augmented Generation) system built using only free and local tools: Google Gemini 1.5 Flash (free tier), sentence-transformers (`all-MiniLM-L6-v2`), ChromaDB, Streamlit, and FastAPI.

---

## 🏗️ System Architecture

Below is the conceptual architecture diagram of the RAG system:

```text
[ Document Ingestion Pipeline ]
  Documents (.pdf, .txt, .docx, .md)
              │
              ▼
    [ Load Documents ]
              │
              ▼
   [ Chunk (Size 512, Overlap 50) ]
              │
              ▼
  [ Embed (all-MiniLM-L6-v2) ]
              │
              ▼
     [ Local ChromaDB ] ◄─────────────────────────────────────┐
                                                             │
                                                             │
[ User Query-Response Loop ]                                  │
          User Query                                         │
              │                                              │
              ▼                                              │
     [ Query Rewriter ] (Uses 3-Turn Conversation History)   │
              │                                              │
              ▼                                              │
      Rewritten Query                                        │
              │                                              │
              ▼                                              │
       [ Embedding ] (all-MiniLM-L6-v2)                      │
              │                                              │
              ▼                                              │
    [ Hybrid Search ] (RRF: Semantic + BM25) ────────────────┘
              │
              ▼
        Top-K Chunks (Score & Context)
              │
              ▼
     [ Gemini 1.5 Flash ] ◄── System Prompt (Enterprise Policy Guardrails)
              │
              ▼
        Final Answer
```

---

## 🚀 Setup Instructions

Follow these steps to run the application locally:

### 1. Prerequisite Installations
Ensure Python 3.10+ is installed on your system.

```bash
# Clone the repository
git clone <repository_url>
cd enterprise-knowledge-assistant

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Environment variables
1. Obtain a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).
2. Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

### 3. Add Documents and Ingest
Store your enterprise files (`.pdf`, `.txt`, `.docx`, `.md`) under `data/sample_docs/`.
Run a quick ingestion script to populate the local persistent Chroma vector database:
```bash
python -c "from rag.ingestion import DocumentIngestionPipeline; DocumentIngestionPipeline().ingest('./data/sample_docs')"
```

### 4. Run the Streamlit Interface
Start the interactive Streamlit chat interface:
```bash
streamlit run app.py
```

### 5. Run the FastAPI REST API
To run the FastAPI backend server:
```bash
python api.py
# Server starts at http://localhost:8000
```
- Query documentation: `POST /ask`
- Add files dynamically: `POST /ingest`
- Health monitoring: `GET /health`

### 6. Run the Evaluation Suite
Evaluate retrieval precision, safety, and correctness across 10 distinct test scenarios:
```bash
python evaluate.py
```

---

## 🛠️ Design Decisions

- **LLM: Google Gemini 1.5 Flash**: Chosen for its fast response latency, generous free tier (15 RPM), and industry-leading context window (1M tokens). Configured with strict system instructions to avoid outside knowledge and prevent hallucinations.
- **Embeddings: `all-MiniLM-L6-v2`**: Runs completely locally (100% free), has a small footprint, and performs exceptionally well on semantic search tasks.
- **Vector DB: ChromaDB**: Lightweight, runs entirely locally, and persists data directly to a directory (`./chroma_db`) without requiring docker containers or server setups.
- **Chunking (Size 512, Overlap 50)**:
  - **Chunk Size = 512**: Balances text chunk detail (context) with high precision embedding match.
  - **Overlap = 50**: Prevents context segmentation or splitting sentences/answers across chunk boundaries.
- **Hybrid Retrieval & RRF**: Combines dense semantic search (matching intent) with BM25 lexical search (matching specific keywords/codes) merged via Reciprocal Rank Fusion (RRF) to ensure the highest search accuracy.

---

## ⚠️ Limitations

- **State Management**: The FastAPI system manages conversation history in memory, meaning history will reset upon restarting the backend application.
- **Language Boundaries**: Local SentenceTransformer models and BM25 tokenizers are highly optimized for English and may have lower performance on multilingual documentation.
- **Local CPU Dependency**: Generating embeddings locally runs on CPU by default, which can slow down ingestion if indexing gigabytes of documentation.

---

## 🔮 Future Improvements

- **Persistent API Chat History**: Implement a Redis or PostgreSQL backend database to persist and manage users' multi-turn chats across FastAPI restarts.
- **Advanced OCR Parsing**: Integrate unstructured engines or PyMuPDF OCR logic to parse text from scanned documents and images.
- **GPU Acceleration**: Add automatic CUDA/MPS device detection in the embedding step to leverage GPU power for large-scale document collections.
