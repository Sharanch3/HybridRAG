<div align="center">

# 📑 HybridRAG: An Intelligent PDF Question-Answering System

**Chat with your PDF documents using the power of Hybrid RAG**

[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.3+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-FF6B35?style=for-the-badge&logo=graphql&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5+-E85D04?style=for-the-badge&logo=databricks&logoColor=white)](https://www.trychroma.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-Embeddings-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Problem Statement

Traditional question-answering systems over documents suffer from a fundamental retrieval trade-off:

- **Dense (semantic) retrieval** using vector embeddings excels at understanding *conceptual similarity* but can miss exact keyword matches, proper nouns, or rare terms.
- **Sparse (keyword) retrieval** using BM25 excels at *exact keyword matching* but fails to grasp semantic relationships or paraphrased queries.

Relying on only one approach leads to poor retrieval quality — missing relevant chunks, hallucinating answers, or failing on domain-specific terminology.

Additionally, most RAG pipelines are *stateless*, meaning they forget previous conversation turns, making multi-turn dialogue over long documents frustrating and inconsistent.

---

## ✅ Solution

**DocRAG** solves these problems by combining both retrieval strategies into a single, coherent pipeline:

1. **Hybrid Retrieval** — A custom `MyEnsembleRetriever` merges a **ChromaDB dense vector retriever** (OpenAI `text-embedding-3-small`) and a **BM25 sparse keyword retriever** using **Reciprocal Rank Fusion (RRF)**. This ensures retrieved chunks are both semantically relevant *and* keyword-accurate.

2. **Stateful Conversation Graph** — Built with **LangGraph**, the pipeline maintains full conversation history across turns using an **SQLite checkpointer**, enabling coherent multi-turn dialogue over uploaded PDFs.

3. **Clean Streamlit UI** — Users can upload one or more PDFs, which are parsed, chunked, and ingested into the vector store in real-time. A chat interface provides instant AI-powered answers grounded in the document content.

---

## 🏗️ Architecture

```
                          ┌─────────────────────────────────┐
                          │          Streamlit UI            │
                          │  (upload PDF · chat interface)   │
                          └────────────────┬────────────────┘
                                           │ user query
                          ┌────────────────▼────────────────┐
                          │         LangGraph Graph          │
                          │                                  │
                          │  ┌──────────────────────────┐   │
                          │  │     retriever_node        │   │
                          │  │                          │   │
                          │  │  ┌─────────┐  ┌───────┐  │   │
                          │  │  │ Chroma  │  │ BM25  │  │   │
                          │  │  │ (dense) │  │(sparse│  │   │
                          │  │  └────┬────┘  └───┬───┘  │   │
                          │  │       │  RRF Fusion │     │   │
                          │  │       └─────┬───────┘     │   │
                          │  │       Top-K Chunks        │   │
                          │  └──────────────────────────┘   │
                          │  ┌──────────────────────────┐   │
                          │  │     generate_node         │   │
                          │  │  Groq LLM + Prompt        │   │
                          │  └──────────────────────────┘   │
                          │                                  │
                          │  SQLite Checkpointer (memory)    │
                          └────────────────┬────────────────┘
                                           │ answer
                          ┌────────────────▼────────────────┐
                          │       Chat Response (UI)         │
                          └─────────────────────────────────┘
```

> See [`architecture/graph.png`](architecture/graph.png) for the full LangGraph state diagram.

---

## 🗂️ Project Structure

```
HybridRAG/
│
├── backend/
│   ├── base_model.py        # Groq LLM initialisation (ChatGroq)
│   ├── custom_class.py      # MyBM25Retriever + MyEnsembleRetriever (RRF)
│   ├── data_loader.py       # PDF → Markdown → chunked Documents
│   ├── graph.py             # LangGraph nodes & compiled graph
│   ├── state.py             # RAGState TypedDict
│   └── vector_store.py      # ChromaDB singleton + ingest logic
│
├── frontend/
│   ├── app.py               # Streamlit entry point
│   ├── chat_history.py      # Render persistent chat messages
│   ├── front_page.py        # Main page layout
│   ├── page_config.py       # Page title / icon config
│   ├── sesssion_state.py    # Session state initialisation
│   └── sidebar.py           # PDF uploader + loaded docs panel
│
├── architecture/
│   └── graph.png            # LangGraph architecture diagram
│
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Tool | Purpose |
|-------|------|---------|
| **LLM** | [Groq](https://groq.com/) (`openai/gpt-oss-120b`) | Fast inference for answer generation |
| **Embeddings** | [OpenAI](https://openai.com/) (`text-embedding-3-small`) | Dense vector embeddings |
| **Vector Store** | [ChromaDB](https://www.trychroma.com/) | Persistent dense retrieval |
| **Sparse Retrieval** | [BM25Okapi](https://pypi.org/project/rank-bm25/) | Keyword-based sparse retrieval |
| **Fusion** | Custom RRF (Reciprocal Rank Fusion) | Combine dense + sparse results |
| **Orchestration** | [LangGraph](https://langchain-ai.github.io/langgraph/) | Stateful RAG pipeline graph |
| **Memory** | SQLite + `langgraph-checkpoint-sqlite` | Persistent conversation history |
| **PDF Parsing** | [PyMuPDF4LLM](https://pymupdf.readthedocs.io/) | Markdown-quality PDF extraction |
| **Chunking** | LangChain `RecursiveCharacterTextSplitter` | Context-aware text splitting |
| **UI** | [Streamlit](https://streamlit.io/) | Interactive web interface |
| **Package Manager** | [uv](https://github.com/astral-sh/uv) | Fast Python package management |

---

## 🔍 How Hybrid Retrieval Works

### Step 1 — Dense Retrieval (ChromaDB)
Each PDF chunk is embedded using OpenAI's `text-embedding-3-small` and stored in a persistent ChromaDB collection. At query time, the top-K semantically similar chunks are retrieved via cosine similarity.

### Step 2 — Sparse Retrieval (BM25)
All document chunks are loaded from ChromaDB at startup and indexed with `BM25Okapi`. Queries are tokenised and scored against this sparse index for exact keyword matching.

### Step 3 — Reciprocal Rank Fusion (RRF)
The `MyEnsembleRetriever` merges results from both retrievers using **RRF scoring**:

```
RRF_score(doc) = Σ  weight_i × (1 / (rank_i + 1))
```

Documents appearing high in both ranked lists receive boosted scores. Duplicates are de-duplicated and the final top-K results are returned as the retrieved context.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.13+**
- API keys for **OpenAI** and **Groq**

### 1. Clone the Repository

```bash
git clone https://github.com/Sharanch3/HybridRAG.git
cd HybridRAG
```

### 2. Install Dependencies

Using **uv** (recommended):
```bash
pip install uv
uv sync
```

Or with **pip**:
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the App

```bash
streamlit run frontend/app.py
```

Open your browser at `http://localhost:8501`.

---

## 🖥️ Usage

1. **Upload a PDF** — Use the sidebar to upload any PDF document and click **Add File**.
2. **Wait for ingestion** — The app parses, chunks, and embeds the PDF (spinner shown).
3. **Start chatting** — Ask questions about the document in the chat input.
4. **Multi-turn conversation** — Follow-up questions are supported thanks to LangGraph's SQLite memory.
5. **Clear & restart** — Use "🗑️ Clear Document" in the sidebar to reset the session.

---

## 🧠 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Custom `MyBM25Retriever` | LangChain's built-in BM25 retriever doesn't integrate cleanly with singletons; a custom `BaseRetriever` subclass gives full control |
| Custom `MyEnsembleRetriever` with RRF | Enables weighted fusion without depending on unstable LangChain community ensemble code |
| Singleton vector store & BM25 index | Avoids re-loading and re-embedding on every query; critical for performance |
| LangGraph with SQLite checkpointer | Provides persistent, thread-safe conversation memory across browser sessions |
| PyMuPDF4LLM for PDF parsing | Produces Markdown-structured output (tables, headings preserved), far superior to plain text extraction |
| `RecursiveCharacterTextSplitter` | Respects natural text boundaries (paragraphs → sentences → words) for coherent chunks |

---

## 🔮 Future Improvements

- [ ] Support for `.docx`, `.txt`, and web URL ingestion
- [ ] Multi-PDF cross-document question answering
- [ ] Source highlighting — display which page/chunk the answer came from
- [ ] Re-ranking with a cross-encoder model (e.g. `ms-marco-MiniLM`)
- [ ] Authentication and per-user vector store namespacing
- [ ] Streaming LLM responses in the UI
- [ ] Evaluation suite (RAGAs / BLEU / faithfulness metrics)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

Built with ❤️ using LangChain · LangGraph · ChromaDB · Groq · Streamlit

</div>