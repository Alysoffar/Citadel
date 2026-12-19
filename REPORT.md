# Citadel — RAG Textbook Chatbot Report

## 1. Objective & Selected Textbook Chapter

**Citadel** is a Retrieval-Augmented Generation (RAG) study assistant that allows students to upload textbook material in PDF format, ask questions through a web-based chat interface, inspect supporting page-level citations, and maintain persistent study sessions.

- **Selected Textbook:** *Python for Everybody: Exploring Data in Python 3* (`pythonlearn.pdf`)
- **Selected Chapter:** **Chapter 8 — Lists** ([data/textbooks/chapter8_lists.pdf](data/textbooks/chapter8_lists.pdf), 18 pages, Sections 8.1–8.16)
- **Repository:** <https://github.com/Alysoffar/Citadel>

---

## 2. RAG Pipeline Architecture

![Citadel RAG Pipeline Architecture](static/images/rag_architecture.svg)

1. **Stage 1 — Document Ingestion:** Uploaded PDFs (`chapter8_lists.pdf`) are parsed page-by-page with `PyPDFLoader` (preserving 1-based page numbers and chapter/section headings), split into overlapping chunks (`chunk_size=1500`, `chunk_overlap=200`), embedded locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`, and persisted in a **ChromaDB** cosine-similarity HNSW index.
2. **Stage 2 — Retrieval & Grounded Generation:** Student questions are embedded with the same `LocalEmbedder` (backed by an LRU cache), matched against active documents in ChromaDB (`top_k=5`), filtered by cosine similarity (`min_similarity=0.25`), and passed to **Groq** (`qwen/qwen3.8-27b`, `temperature=0.1`) via LangChain LCEL—producing either a cited answer with expandable reference cards or a strict refusal when the textbook lacks supporting evidence.

---

## 3. Implementation Summary

| Component | Implementation | Configuration / Notes |
|---|---|---|
| **Document Loader** | `citadel/infrastructure/loaders/pdf_chunker.py` (`PyPDFLoader`) | Extracts text per page with 1-based `page_number`, `source_file`, `chapter_number`, and `section_number` metadata. Also supports `.docx`, `.txt`, `.md`, `.csv`, and `.html`. |
| **Chunking** | LangChain `RecursiveCharacterTextSplitter` | `chunk_size=1500`, `chunk_overlap=200`, `separators=["\n\n", "\n", ". ", " ", ""]`. Generates deterministic SHA-256 `chunk_id`s for idempotent ingestion. |
| **Embeddings** | `citadel/infrastructure/llm/local_embedder.py` (`HuggingFaceEmbeddings`) | `sentence-transformers/all-MiniLM-L6-v2` running locally on CPU with normalized embeddings (`normalize_embeddings=True`). No API key required. |
| **Vector Store** | `citadel/infrastructure/vectorstore/chroma_repository.py` (`langchain-chroma`) | Persistent local **ChromaDB** configured with `collection_metadata={"hnsw:space": "cosine"}` so `similarity_search` scores directly map to cosine similarity (`1.0 - distance`). |
| **Retrieval & Filtering** | `citadel/api/routes.py` + `citadel/core/query_cache.py` | Top-`k=5` search with active-document metadata filtering and optional chapter filtering. LRU query embedding/context caching reduces repeat latency. |
| **LLM Generation** | `citadel/infrastructure/llm/groq_generator.py` (`ChatGroq` + LCEL) | `qwen/qwen3.8-27b`, `temperature=0.1`, `max_tokens=2048`. Enforces inline `[Source: filename, Page: X]` citations and replies with a strict refusal message when evidence is insufficient. |
| **Persistence** | `citadel/infrastructure/database/sqlite_repository.py` (SQLite) | Stores documents, ingestion jobs, notebook sessions, chat history, and pinned notes in `citadel.db`. |
| **GUI** | FastAPI + HTML/CSS/JS (`static/`) | Drag-and-drop PDF upload with multi-stage progress, persistent notebook history, source selection checkboxes, **Grounded / No evidence found** badges, latency display, expandable **supporting reference cards**, and 5 study tools (flashcards, quiz, summarize, key terms, explain simply). |

> **Stack Note:** Rather than Streamlit/Gradio, Citadel uses a FastAPI backend with a custom responsive web GUI (`static/`), fulfilling all required GUI capabilities (PDF upload, chat, supporting citations, conversation history, and out-of-scope refusal).

---

## 4. Key Bug Fix Discovered During Evaluation

During the first evaluation run, `ChromaRepository` omitted `collection_metadata={"hnsw:space": "cosine"}`, causing ChromaDB to default to **squared L2 distance** (`0.0–4.0`) while the repository computed `1.0 - distance` as if it were cosine distance. As a result, valid in-scope matches fell below `min_similarity=0.25` (e.g., `Q8: -0.004`, `OOS1: -0.801`).

Adding `collection_metadata={"hnsw:space": "cosine"}` in `citadel/infrastructure/vectorstore/chroma_repository.py` cleanly separated in-scope and out-of-scope cosine similarities:

| Question Group | Before Fix (L2² treated as cosine) | After Fix (True Cosine Similarity) |
|---|---|---|
| **In-scope (`Q1–Q12`)** | `-0.004` to `0.433` | **`0.498` to `0.716`** |
| **Out-of-scope (`OOS1–OOS3`)** | `-0.801` to `-0.546` | **`0.100` to `0.227`** |

---

## 5. Evaluation Methodology & Results

The end-to-end evaluation script ([tests/evaluation/evaluate_pipeline.py](tests/evaluation/evaluate_pipeline.py)) ingests `data/textbooks/chapter8_lists.pdf` into an isolated temporary ChromaDB collection and evaluates **15 questions**:

- **12 in-scope questions (`Q1–Q12`)** spanning Sections 8.1 through 8.13.
- **3 out-of-scope questions (`OOS1–OOS3`)** unrelated to Python lists (geography, C++ BSTs, biology) to verify refusal behavior.

Raw outputs are saved in [tests/evaluation/evaluation_results.json](tests/evaluation/evaluation_results.json).

### 5.1 Aggregate Metrics

- **Chapter Chunks Indexed:** `30` chunks from `18` pages (`chunking = 634.6 ms`, `embedding = 855.6 ms`)
- **In-Scope Grounded Answer Rate:** **11 / 12 (91.7%)**
- **Out-of-Scope Refusal Rate:** **3 / 3 (100.0%)**
- **Inline Citation Rate (in-scope):** **11 / 12 (91.7%)**
- **Expected Page Retrieval Hit Rate:** **11 / 12 (91.7%)**
- **Average Keyword Hit Rate (in-scope):** **86.8%** (`94.7%` across the 11 answered questions)
- **Unthrottled Response Latency (`Q1`, `Q2`):** `1,146–1,365 ms` *(later sequential queries encountered Groq free-tier TPM rate-limit retries, bringing overall average latency to `17.0 s`)*

### 5.2 Per-Question Results

| ID | Section | Question | Top Sim | Expected Pages | Retrieved Pages | Page Hit | KW Hit | Grounded / Refused | Cite | Latency (ms) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Q1** | 8.1 | Values inside a list & allowed data types | 0.596 | [1] | [1, 2, 7, 15, 16] | Yes | 100% | Grounded | Yes | 1,365 | PASS |
| **Q2** | 8.2 | Lists vs. strings mutability | 0.670 | [2] | [1, 2, 9, 12, 15] | Yes | 67% | Grounded | Yes | 1,146 | PASS |
| **Q3** | 8.2 | Out-of-bounds access & negative index | 0.512 | [2] | [1, 2, 6, 15, 17] | Yes | 100% | Grounded | Yes | 18,810 | PASS |
| **Q4** | 8.4 | `+` and `*` operators on lists | 0.534 | [3] | [1, 2, 6, 11, 12] | No | 0% | Refused (strict) | No | 24,154 | FAIL |
| **Q5** | 8.5 | Slice operator & `t[:]` | 0.674 | [4] | [2, 4, 10, 12, 15] | Yes | 100% | Grounded | Yes | 24,193 | PASS |
| **Q6** | 8.6 | `append` vs. `extend` & return value | 0.556 | [4, 5] | [4, 5, 11, 12, 13] | Yes | 100% | Grounded | Yes | 24,457 | PASS |
| **Q7** | 8.7 | Three ways to delete list elements | 0.600 | [5, 6] | [5, 6, 11, 12, 16] | Yes | 100% | Grounded | Yes | 21,480 | PASS |
| **Q8** | 8.8 | Built-in functions on lists | 0.498 | [6] | [6, 11, 12, 13, 17] | Yes | 100% | Grounded | Yes | 27,589 | PASS |
| **Q9** | 8.9 | String ↔ list conversion (`list`, `split`, `join`) | 0.504 | [7, 8] | [7, 8, 9, 13, 14] | Yes | 100% | Grounded | Yes | 14,532 | PASS |
| **Q10** | 8.11 | Object identity (`is`) for strings vs. lists | 0.716 | [9] | [1, 9, 10, 12, 15] | Yes | 100% | Grounded | Yes | 37,840 | PASS |
| **Q11** | 8.12 | Aliasing and why it is error-prone | 0.622 | [10] | [2, 10, 11, 12] | Yes | 75% | Grounded | Yes | 6,725 | PASS |
| **Q12** | 8.13 | `append` vs. `+` inside a function | 0.589 | [10, 11] | [5, 11, 12, 13, 15] | Yes | 100% | Grounded | Yes | 22,892 | PASS |
| **OOS1** | OOS | Capital & population of France | 0.100 | — | [6, 7, 8, 15, 18] | — | — | Refused | — | 11,688 | PASS |
| **OOS2** | OOS | Binary search tree in C++ | 0.227 | — | [1, 12, 13, 15, 16] | — | — | Refused | — | 9,784 | PASS |
| **OOS3** | OOS | Causes of photosynthesis in plants | 0.103 | — | [1, 2, 15, 17, 18] | — | — | Refused | — | 8,588 | PASS |

---

## 6. Analysis & Future Improvements

1. **Failure Case (`Q4` — Symbolic Operators):** Dense vector embeddings struggled to match single-character symbols (`+` and `*`) to page 3 (Section 8.4). Crucially, the LLM **refused to fabricate** an answer without supporting context in the retrieved passages, confirming strict grounding. Adding **hybrid retrieval (BM25 + dense vectors)** or a cross-encoder reranker would resolve symbolic/exact-term queries.
2. **Paraphrase Sensitivity (`Q2`, `Q11`):** Both answers were factually complete and properly cited; they scored 67% and 75% on literal keyword checks solely because the LLM paraphrased concepts (e.g., *"string methods return a new string"* instead of the literal word `"immutable"`, and *"aliasing"* instead of `"aliased"`).
3. **Out-of-Scope Handling:** All three unrelated questions scored below `min_similarity=0.25` and returned the exact refusal message without hallucinating.
4. **Future Work:** Pass recent conversation turns into the generation prompt for multi-turn follow-up resolution, and add a reranker or hybrid BM25 retriever.

---

## 7. Reproducing the Application & Evaluation

```powershell
# 1. Activate environment and configure .env (copy from .env.example)
.\.venv\Scripts\Activate.ps1

# 2. Run the web application (http://localhost:8000)
python app.py

# 3. Run the 15-question RAG evaluation
python tests/evaluation/evaluate_pipeline.py
```
