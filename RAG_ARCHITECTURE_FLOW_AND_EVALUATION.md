# Smart Literature Review Assistant: Comprehensive System Architecture, Data Flow, and Evaluation Guide

> **Document Purpose:** This document provides an exhaustive, code-grounded reference explaining the entire architecture, implementation, data flows, AI model usage, and empirical evaluation methodology of the **Smart Literature Review Assistant**. It is specifically structured to support viva defense, technical interviews, and research paper presentation.

---

## Table of Contents
1. [Project at a Glance](#1-project-at-a-glance)
2. [Detailed System Architecture by Layers](#2-detailed-system-architecture-by-layers)
3. [Deep Dive: What Happens When a PDF is Uploaded?](#3-deep-dive-what-happens-when-a-pdf-is-uploaded)
4. [Exact PDF Processing Pipeline Flow](#4-exact-pdf-processing-pipeline-flow)
5. [Exact AI Model Usage During Ingestion & Querying](#5-exact-ai-model-usage-during-ingestion--querying)
6. [Exact Model Data Flow](#6-exact-model-data-flow)
7. [VectorRAG Architecture & Pipeline](#7-vectorrag-architecture--pipeline)
8. [GraphRAG Architecture & Pipeline](#8-graphrag-architecture--pipeline)
9. [HybridRAG Architecture & Fusion Pipeline](#9-hybridrag-architecture--fusion-pipeline)
10. [VectorRAG vs. GraphRAG vs. HybridRAG Comparative Analysis](#10-vectorrag-vs-graphrag-vs-hybridrag-comparative-analysis)
11. [Complete Query Execution Flow](#11-complete-query-execution-flow)
12. [Data Transformations: From Raw Bytes to Natural Answers](#12-data-transformations-from-raw-bytes-to-natural-answers)
13. [Evaluation Methodology & Benchmark Setup](#13-evaluation-methodology--benchmark-setup)
14. [Evaluation Pipeline Flowchart](#14-evaluation-pipeline-flowchart)
15. [Detailed Evaluation Metrics & Mathematical Formulas](#15-detailed-evaluation-metrics--mathematical-formulas)
16. [Retrieval Evaluation vs. Generation Evaluation vs. Faithfulness](#16-retrieval-evaluation-vs-generation-evaluation-vs-faithfulness)
17. [Empirical Evaluation Results](#17-empirical-evaluation-results)
18. [Deep Interpretation of Evaluation Results](#18-deep-interpretation-of-evaluation-results)
19. [End-to-End Concrete Worked Example](#19-end-to-end-concrete-worked-example)
20. [Exhaustive Model Usage Directory](#20-exhaustive-model-usage-directory)
21. [Critical Distinction: AI Models vs. Software Tools](#21-critical-distinction-ai-models-vs-software-tools)
22. [Current Implementation vs. Reference / Previous Configuration](#22-current-implementation-vs-reference--previous-configuration)
23. [Comprehensive Viva & Technical Interview Questions & Answers](#23-comprehensive-viva--technical-interview-questions--answers)
24. [Final Master System Flowchart](#24-final-master-system-flowchart)
25. [Final Quick-Reference Viva Cheat Sheet](#25-final-quick-reference-viva-cheat-sheet)

---

# 1. Project at a Glance

### 1.1 Problem Statement
Scientific literature is expanding at an unsustainable rate. Researchers face severe information overload when searching for specific methodologies, metrics, and experimental claims across dense academic PDFs. While Large Language Models (LLMs) can synthesize answers, general-purpose LLMs suffer from **factual hallucinations**, lack access to newly published or private research papers, and fail to provide auditable source citations.

### 1.2 User Inputs & System Outputs
- **User Provides:** Research paper PDFs (uploaded via web interface) and natural-language research questions (e.g., *"What evaluation metrics are used in the paper?"*).
- **System Returns:** A grounded, natural-language answer (1–3 sentences), granular source citations (Paper ID, Chunk ID, Page Number, Section Header, Original Filename), retrieved evidence chunks, extracted graph facts, and end-to-end execution latency metrics.

### 1.3 Why RAG is Needed
Retrieval-Augmented Generation (RAG) decouples **knowledge retrieval** from **text synthesis**:
1. **Eliminates Hallucinations:** The generator is strictly conditioned on external retrieved passages rather than relying solely on parametric memory.
2. **Zero Training Cost:** Dynamic knowledge insertion without expensive model retraining or fine-tuning.
3. **Traceability:** Every factual assertion can be audited against exact document page numbers.

### 1.4 The Three Evaluated RAG Paradigms
- **VectorRAG:** Encodes unstructured text chunks into dense semantic embeddings and retrieves top-$k$ nearest neighbors using cosine similarity.
- **GraphRAG:** Constructs a structured knowledge graph (entities and relationships), executes multi-hop Cypher path traversals, and maps paths back to source text chunks.
- **HybridRAG:** Fuses dense vector similarity search, Okapi BM25 lexical keyword retrieval, and graph structural relationships using Reciprocal Rank Fusion (RRF).

---

### 1.5 Code-Grounded High-Level Architecture Diagram

```text
                                       USER
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │   React Web Frontend (Vite) │
                         │  (PdfUpload, QuestionForm,  │
                         │   ModeSelector, AnswerPanel)│
                         └──────────────┬──────────────┘
                                        │
                            HTTP / Multipart Form-Data
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │   FastAPI Backend Server    │
                         │   (papers.py, vector_rag.py,│
                         │   graph_rag.py, hybrid_rag) │
                         └──────────────┬──────────────┘
                                        │
             ┌──────────────────────────┴──────────────────────────┐
             │                                                     │
             ▼                                                     ▼
     DOCUMENT INGESTION FLOW                              RUNTIME QUERY FLOW
             │                                                     │
    [pypdf Page Extraction]                               [Query Embedding: MiniLM]
             │                                                     │
 [LlamaIndex Semantic Chunking]                                    ▼
 (all-MiniLM-L6-v2, buffer=1, p=95)                   ┌────────────────────────────┐
             │                                        │  Multi-Modal Retrieval     │
             ▼                                        ├─────────────┬──────────────┤
    Persistent JSON Chunks                            │ VectorRAG   │ Neo4j Vector │
    (backend/data/chunks/)                            │ GraphRAG    │ Neo4j Cypher │
             │                                        │ HybridRAG   │ Vector+BM25+G│
             ▼                                        └─────────────┴──────┬───────┘
 ┌───────────────────────────────┐                                         │
 │ Knowledge Stores              │                                         ▼
 ├───────────────────────────────┤                               [Reciprocal Rank Fusion]
 │ • Neo4j Vector Index (384-d)  │                               (k=60 dense + BM25)
 │ • Neo4j Property Graph        │                                         │
 │ • In-Memory BM25 Corpus       │                                         ▼
 └───────────────────────────────┘                               [Context Construction]
                                                                 (Evidence 1..k + Facts)
                                                                           │
                                                                           ▼
                                                                 [FLAN-T5-Small LLM]
                                                                 (Prompt + Validation)
                                                                           │
                                                                           ▼
                                                                 [Grounded Answer]
                                                                 (+ Source Citations)
```

---

# 2. Detailed System Architecture by Layers

The application follows a clean, decoupled 7-layer architecture.

### Layer 1 — Presentation Layer (React Frontend)
- **Framework:** React 18 with Vite build tooling (`frontend/src/`).
- **Components:**
  - `PdfUpload.jsx`: File selection, drag-and-drop, upload progress bar, and paper metadata display.
  - `QuestionForm.jsx`: Text input area, sample question prompts, and submit button.
  - `ModeSelector.jsx`: Selector toggling between `VectorRAG`, `GraphRAG`, `HybridRAG`, and `Compare All`.
  - `VectorIndexPanel.jsx`: Controls and monitors vector and graph indexing status per paper.
  - `AnswerPanel.jsx`: Renders the synthesized natural-language answer, execution timings, and comparison cards.
  - `SourceList.jsx`: Renders collapsible citation pills with Paper ID, Chunk ID, Page, and Section.
- **API Client:** `frontend/src/services/api.js` using native `fetch` and `XMLHttpRequest` with centralized error handling.

### Layer 2 — Application / API Layer (FastAPI Backend)
- **Framework:** FastAPI with Uvicorn (`backend/app/main.py`).
- **Lifespan Manager:** Initializes logging, checks model configuration, and ensures storage directories exist (`data/papers`, `data/processed`, `data/chunks`).
- **API Routers:**
  - `api/papers.py`: `POST /api/papers/upload`, `GET /api/papers`, `GET /api/papers/{id}/chunks`.
  - `api/vector_rag.py`: `POST /api/rag/vector/index/{id}`, `POST /api/rag/vector/query`, `POST /api/rag/vector/retrieve`.
  - `api/graph_rag.py`: `POST /api/rag/graph/index/{id}`, `POST /api/rag/graph/query`, `POST /api/rag/graph/retrieve`.
  - `api/hybrid_rag.py`: `POST /api/rag/hybrid/query`.
  - `api/health.py`: Healthcheck endpoint verifying Neo4j and backend readiness.

### Layer 3 — Document Processing & Ingestion Layer
- **PDF Extraction:** `pypdf.PdfReader` in `backend/app/ingestion/pdf_ingestor.py` extracting clean text per page without flattening.
- **Metadata Extraction:** Extracts title, author list, publication year, and total pages.
- **Semantic Chunking:** LlamaIndex `SemanticSplitterNodeParser` in `backend/app/ingestion/semantic_chunker.py` using cosine distances between sentence windows.
- **Persistence:** `backend/app/ingestion/persistence.py` writing raw PDFs to `data/papers/`, page text to `data/processed/{id}.json`, and chunks to `data/chunks/{id}.json`.

### Layer 4 — Knowledge & Indexing Layer
- **Neo4j Native Vector Index:**
  - Index Target: `literature_vector_dev` on node label `:LiteratureChunkDev`.
  - Dimension: 384 dimensions matching `sentence-transformers/all-MiniLM-L6-v2`.
  - Metric: Cosine similarity.
  - Implemented in: `backend/app/rag/vector_rag/indexer.py` via `Neo4jVectorStore`.
- **Neo4j Property Graph Store:**
  - Nodes: `:Entity` (named entities, concepts) and `:Chunk` (text chunk nodes).
  - Relationships: `RELATED_TO` (domain connections), `MENTIONS` (chunk to entity), `MENTIONED_IN` (entity to chunk).
  - Implemented in: `backend/app/rag/graph_rag/store.py` (`ApoCFreeNeo4jPropertyGraphStore`).
- **Lexical BM25 Store:**
  - In-memory Okapi BM25 index generated dynamically over chunk texts in `data/chunks/{id}.json`.
  - Implemented in: `backend/app/rag/hybrid_rag/service.py` (`BM25Retriever`).

### Layer 5 — Retrieval Layer
- **Vector Retrieval:** Queries Neo4j vector index with query embedding, returning top-$k$ nearest chunk nodes.
- **Graph Retrieval:** Keyword extraction from query -> matches `:Entity` nodes -> executes 2-hop Cypher traversal -> resolves source chunks.
- **Lexical Retrieval:** Tokenizes query -> computes BM25 document scores across all corpus chunks.

### Layer 6 — Fusion Layer
- **Reciprocal Rank Fusion (RRF):** Fuses dense vector candidates and BM25 lexical candidates using rank positions with constant $k=60$.
- **Graph Fact Deduplication:** Extracts relational facts (`source -[relation]-> target`), deduplicates them, and combines them with top fused chunks.

### Layer 7 — Answer Synthesis & Generation Layer
- **Language Model:** `google/flan-t5-small` (80M parameters) running locally via HuggingFace Transformers.
- **Validation & Anti-Leakage:** `backend/app/rag/vector_rag/prompts.py` strips prompt instructions, enforces clean 1–3 sentence answers, rejects table dumps, and enforces conservative refusal (*"The available evidence does not provide enough information..."*) when evidence is insufficient.

---

# 3. Deep Dive: What Happens When a PDF is Uploaded?

The PDF upload lifecycle is a 12-stage sequential pipeline.

```text
[User selects PDF]
       │
       ▼ (1)
[React FormData XHR]
       │
       ▼ (2)
[POST /api/papers/upload]
       │
       ▼ (3)
[File Validation & Magic Bytes]
       │
       ▼ (4)
[Allocate ID & Save PDF] ──> backend/data/papers/P017.pdf
       │
       ▼ (5)
[pypdf Page Extraction]
       │
       ▼ (6)
[Metadata Extraction]
       │
       ▼ (7)
[Document Objects Assembly]
       │
       ▼ (8)
[Semantic Chunking Engine] <── sentence-transformers/all-MiniLM-L6-v2 (Buffer=1, p=95)
       │
       ▼ (9)
[Write Processed & Chunk JSON] ──> backend/data/processed/P017.json & chunks/P017.json
       │
       ▼ (10)
[Vector Indexing Call] ──> Neo4j Vector Index (:LiteratureChunkDev, 384-d)
       │
       ▼ (11)
[Graph Indexing Call]  ──> Neo4j Property Graph (:Entity, :Chunk, RELATED_TO)
       │
       ▼ (12)
[Ready for Querying]
```

### 3.1 Step 1 — User Selects PDF in UI
- **File:** `frontend/src/components/PdfUpload.jsx`.
- **Action:** User drags and drops or browses for a file via `<input type="file" accept=".pdf" />`.
- **Validation:** React component checks that file extension is `.pdf` and size is $> 0$ bytes.

### 3.2 Step 2 — Frontend Transmits Multipart Form-Data
- **File:** `frontend/src/services/api.js` (`uploadPaper()`).
- **Transport:** Standard `XMLHttpRequest` wrapped in a Promise.
- **Payload:** `multipart/form-data` with form key `"file"` containing raw binary PDF bytes.
- **Progress:** `xhr.upload.onprogress` calculates percentage completed for the UI progress bar.

### 3.3 Step 3 — FastAPI Endpoint Interception
- **File:** `backend/app/api/papers.py` (`upload_paper()`).
- **Endpoint:** `POST /api/papers/upload`.
- **Parameter:** `file: UploadFile = File(...)`. Reads content into memory via `await file.read()`.
- **Dependency:** Injects `IngestionService` via FastAPI's `Depends(get_ingestion_service)`.

### 3.4 Step 4 — PDF Validation & Magic Byte Verification
- **File:** `backend/app/ingestion/pdf_ingestor.py` (`validate_pdf_upload()`).
- **Checks:**
  1. Filename is non-empty and sanitized via `Path(filename).name`.
  2. File extension is strictly `.pdf`.
  3. Content is non-empty.
  4. Header check: Verifies file starts with `%PDF` magic bytes (`content.lstrip().startswith(b"%PDF")`).
  5. Structure check: Opens with `pypdf.PdfReader` to ensure file is uncorrupted.

### 3.5 Step 5 — Paper ID Allocation & Raw Storage
- **File:** `backend/app/ingestion/persistence.py` (`allocate_paper_path()`).
- **Identifier:** Generates next sequential Paper ID formatted as `P001`, `P002`, ..., `P017`.
- **Storage:** Writes binary stream to disk: `backend/data/papers/{paper_id}.pdf`.

### 3.6 Step 6 — Text Extraction per Page
- **File:** `backend/app/ingestion/pdf_ingestor.py` (`extract_pages()`).
- **Engine:** `pypdf.PdfReader(BytesIO(content))`.
- **Processing:** Iterates through every page: `page.extract_text()`.
- **Output:** List of `PageText` objects retaining document structure: `[PageText(paper_id='P017', page=1, text='...'), ...]`.
- **Safety:** Raises `422 Unprocessable Entity` if the PDF contains zero extractable text (e.g. scanned image PDF).

### 3.7 Step 7 — Document & Metadata Synthesis
- **File:** `backend/app/ingestion/document_processor.py` (`build_paper_metadata()`, `pages_to_documents()`).
- **Metadata:** Extracts PDF docinfo (`/Title`, `/Author`, `/CreationDate`).
- **Document Model:** Converts each page into a LlamaIndex `Document` containing page number, filename, paper ID, and page text.

### 3.8 Step 8 — Semantic Chunking Execution
- **File:** `backend/app/ingestion/semantic_chunker.py` (`SemanticChunker.chunk_documents()`).
- **Parser:** LlamaIndex `SemanticSplitterNodeParser.from_defaults()`.
- **Parameters:**
  - `buffer_size = 1`: Considers 1 sentence before and 1 sentence after split boundary.
  - `breakpoint_percentile_threshold = 95`: Computes semantic similarity between consecutive sentence groups. A boundary is established when similarity drops below the 5th percentile (distance exceeds 95th percentile).
- **AI Model:** `sentence-transformers/all-MiniLM-L6-v2` encodes candidate sentence windows.
- **Section Detection:** Evaluates headings to assign section labels (e.g., `Abstract`, `Introduction`, `Results`).
- **Chunk Identifiers:** Formatted deterministically: `{paper_id}_C001`, `{paper_id}_C002`, etc.

### 3.9 Step 9 — Persistence of Chunks and Processed Metadata
- **File:** `backend/app/ingestion/persistence.py`.
- **Disk Writes:**
  1. `backend/data/processed/{paper_id}.json`: Processed paper summary, page texts, and chunking configuration.
  2. `backend/data/chunks/{paper_id}.json`: Complete list of semantic chunks with `chunk_id`, `paper_id`, `page`, `section`, and `text`.

### 3.10 Step 10 — Vector Indexing in Neo4j
- **File:** `backend/app/rag/vector_rag/indexer.py` (`VectorRAGService.index_paper()`).
- **Trigger:** Frontend invokes `POST /api/rag/vector/index/{paper_id}`.
- **Process:**
  1. Loads chunks from `data/chunks/{paper_id}.json`.
  2. Embeds each chunk text into a 384-dimensional vector using `all-MiniLM-L6-v2`.
  3. Connects to `Neo4jVectorStore` using index `literature_vector_dev` on node label `:LiteratureChunkDev`.
  4. Writes vector nodes with properties: `id`, `text`, `paper_id`, `page`, `section`, `embedding`.

### 3.11 Step 11 — Knowledge Graph Indexing in Neo4j
- **File:** `backend/app/rag/graph_rag/service.py` (`GraphRAGService.index_paper()`).
- **Trigger:** Frontend invokes `POST /api/rag/graph/index/{paper_id}`.
- **Process:**
  1. Chunks are converted into LlamaIndex `TextNode` objects.
  2. Entities and relationships are extracted.
  3. Connects to `ApoCFreeNeo4jPropertyGraphStore`.
  4. Deletes stale relations for this paper and inserts `:Entity` nodes, `:Chunk` nodes, and `RELATED_TO` relationships.

### 3.12 Step 12 — Ready for Questions
- Status is returned to frontend. The paper is indexed and immediately searchable in VectorRAG, GraphRAG, and HybridRAG.

---

# 4. Exact PDF Processing Pipeline Flow

```text
                           Raw PDF Upload
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  validate_pdf_upload  │ ──► [Non-PDF/Empty? Raise 400/422]
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  allocate_paper_path  │ ──► Writes to backend/data/papers/P017.pdf
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │     extract_pages     │ ──► pypdf: Extracts text per page
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │   read_pdf_metadata   │ ──► Extracts Title, Author, Year
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  pages_to_documents   │ ──► Assembles LlamaIndex Documents
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │    Semantic Chunker   │ ◄── all-MiniLM-L6-v2 (buffer=1, p=95)
                     └───────────┬───────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
         [Chunk Text Records]       [Semantic Metadata]
         • chunk_id (P017_C001)     • buffer_size: 1
         • paper_id: P017           • percentile_threshold: 95
         • page: 1, section: Intro  • embed_model: all-MiniLM
                    │                         │
                    └────────────┬────────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Persistence to Disk   │
                     ├───────────────────────┤
                     │ data/processed/P017   │
                     │ data/chunks/P017      │
                     └───────────┬───────────┘
                                 │
             ┌───────────────────┴───────────────────┐
             ▼                                       ▼
 ┌───────────────────────┐               ┌───────────────────────┐
 │ Neo4j Vector Indexing │               │ Neo4j Graph Indexing  │
 ├───────────────────────┤               ├───────────────────────┤
 │ • all-MiniLM-L6-v2    │               │ • Entity Extraction   │
 │ • 384-d dense vectors │               │ • Property Graph Store│
 │ • :LiteratureChunkDev │               │ • :Entity, :Chunk     │
 └───────────────────────┘               └───────────────────────┘
```

---

# 5. Exact AI Model Usage During Ingestion & Querying

| Pipeline Stage | Input | Component Used | AI Model? | Exact Model / Library Name | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PDF Text Extraction** | Binary PDF stream | `pypdf.PdfReader` | ❌ No AI Model | Python Library (`pypdf`) | Extracts text characters from PDF content streams. |
| **Document Structuring** | Page text strings | `document_processor.py` | ❌ No AI Model | Custom Python code | Assigns metadata, paper IDs, and section tags. |
| **Semantic Chunking** | Sentence windows | LlamaIndex `SemanticSplitterNodeParser` | ✅ **AI Model** | `sentence-transformers/all-MiniLM-L6-v2` | Computes semantic distance between adjacent sentence groups to locate split points. |
| **Vector Indexing** | Semantic chunks | `Neo4jVectorStore` | ✅ **AI Model** | `sentence-transformers/all-MiniLM-L6-v2` | Generates 384-dimensional dense embeddings stored in Neo4j. |
| **Graph Construction** | Semantic chunks | `extractor.py` + Cypher | ❌ No AI Model (Local Mode) | Rule-based entity canonicalization | Normalizes capitalized terms and writes `:Entity` and `:Chunk` nodes into Neo4j. |
| **Query Embedding** | User question | `VectorRAGService` | ✅ **AI Model** | `sentence-transformers/all-MiniLM-L6-v2` | Embeds query string into 384-d vector for cosine similarity search. |
| **Vector Retrieval** | Query vector | Neo4j Vector Index | ❌ No AI Model | Neo4j Vector Search Engine | Computes cosine similarity across indexed vectors in the database. |
| **Lexical Retrieval** | Query text | `BM25Retriever` | ❌ No AI Model | Okapi BM25 algorithm ($k_1=1.5, b=0.75$) | Computes term frequency / inverted document frequency scores. |
| **Graph Traversal** | Query entities | Neo4j Cypher engine | ❌ No AI Model | Neo4j Database Query Engine | Executes 2-hop graph path queries matching entity keywords. |
| **Answer Synthesis** | Prompt + Context | `VectorRAGService` / `flan-t5` | ✅ **AI Model** | `google/flan-t5-small` (80M parameters) | Synthesizes a direct natural-language answer grounded in evidence. |
| **Evaluation Similarity** | Answer vs Ground Truth | `metrics.py` | ✅ **AI Model** | `sentence-transformers/all-MiniLM-L6-v2` | Computes cosine similarity between generated answer and ground truth answer. |

---

# 6. Exact Model Data Flow

```text
1. INGESTION DATA FLOW:
   PDF File (bytes)
         ↓  [pypdf - non-AI]
   Page Strings
         ↓  [all-MiniLM-L6-v2 - AI Model]
   Semantic Chunks (JSON)
         ↓  [all-MiniLM-L6-v2 - AI Model]
   384-d Embeddings ──► Neo4j Native Vector Index

2. VECTOR RETRIEVAL FLOW:
   User Query String
         ↓  [all-MiniLM-L6-v2 - AI Model]
   384-d Query Vector
         ↓  [Neo4j Cosine Search - non-AI]
   Top-5 Retrieved Chunk Records

3. GRAPH RETRIEVAL FLOW:
   User Query String
         ↓  [Keyword Extractor - non-AI]
   Extracted Keyword Entities
         ↓  [Neo4j 2-Hop Cypher Traversal - non-AI]
   Graph Relationship Triplets + Associated Source Chunks

4. HYBRID RETRIEVAL FLOW:
   Top-5 Vector Chunks + Top-5 BM25 Chunks
         ↓  [Reciprocal Rank Fusion - non-AI]
   Fused Top Chunks + Graph Relationship Facts

5. ANSWER GENERATION FLOW:
   Structured Evidence Context + Question
         ↓  [google/flan-t5-small - AI Model]
   Generated Raw Output
         ↓  [Anti-Leakage Validator - non-AI]
   Final Grounded Answer (1–3 sentences) + Citations
```

---

# 7. VectorRAG Architecture & Pipeline

```text
                    DOCUMENT INGESTION (Indexing Time)
                    ──────────────────────────────────
                       Research Paper PDF
                               │
                               ▼
                       Text Extraction (pypdf)
                               │
                               ▼
                    Semantic Chunks (all-MiniLM)
                               │
                               ▼
                    Embedding: all-MiniLM-L6-v2
                               │
                               ▼
                   384-Dimensional Vectors
                               │
                               ▼
                 Neo4j Native Vector Index
                 (Target: literature_vector_dev)
                 (Node Label: LiteratureChunkDev)


                    QUERY PROCESSING (Runtime)
                    ──────────────────────────
                       User Question
                               │
                               ▼
                    Query Embedding: all-MiniLM-L6-v2
                               │
                               ▼
                   384-Dimensional Query Vector
                               │
                               ▼
                 Neo4j Vector Cosine Search
                               │
                               ▼
                  Top-K Chunks (default k=5)
                               │
                               ▼
                    Context Construction:
                 "Evidence 1: [Chunk Text 1]
                  Evidence 2: [Chunk Text 2]"
                               │
                               ▼
                 Generation: google/flan-t5-small
                               │
                               ▼
                 Grounded Answer + Source Citations
```

### Technical Implementation Details:
- **Index Function:** `backend/app/rag/vector_rag/indexer.py` (`connect_vector_store()`).
- **Query Function:** `backend/app/rag/vector_rag/service.py` (`VectorRAGService.query()`).
- **Context Construction:** Filters out academic table noise with `filter_table_noise()` and passes clean text blocks as `Evidence 1:\n...`.

---

# 8. GraphRAG Architecture & Pipeline

```text
                    GRAPH CONSTRUCTION (Ingestion)
                    ──────────────────────────────
                       Semantic Document Chunks
                               │
                               ▼
                   Entity & Concept Extraction
                               │
                               ▼
                   Canonicalization & Linking
                               │
                               ▼
                 Neo4j Property Graph Storage:
                 • (:Entity {name, paper_id})
                 • (:Chunk {chunk_id, text, page})
                 • [:RELATED_TO], [:MENTIONS]


                    GRAPH QUERY EXECUTION (Runtime)
                    ───────────────────────────────
                       User Question
                               │
                               ▼
                   Entity Keyword Matching
                               │
                               ▼
                   Cypher Multi-Hop Traversal:
                   MATCH (a:`Entity`)-[r:RELATED_TO*1..2]->(b)
                   WHERE a.paper_id IN $paper_ids
                               │
                               ▼
                   Retrieved Graph Triplets:
                   "VectorRAG -[EVALUATED_ON]-> Single_Paper"
                               │
                               ▼
                   Associated Source Chunk Retrieval
                               │
                               ▼
                   Context Construction:
                   "Graph facts: [Triplets]
                    Evidence 1: [Chunk Text]"
                               │
                               ▼
                 Generation: google/flan-t5-small
                               │
                               ▼
                 Grounded Answer + Graph Entity Sources
```

### Technical Implementation Details:
- **Store Implementation:** `backend/app/rag/graph_rag/store.py` (`ApoCFreeNeo4jPropertyGraphStore`).
- **Traversal Query:** Executes pure Cypher path traversals up to depth 2, entirely bypassing third-party APOC dependencies for maximum environment compatibility.
- **Corpus Statistics in Neo4j:** Evaluated over **517 entities**, **379 chunk nodes**, and **3,177 relationships**.

---

# 9. HybridRAG Architecture & Fusion Pipeline

HybridRAG composes dense vector search, lexical keyword matching, graph structural traversals, and Reciprocal Rank Fusion.

```text
                                USER QUESTION
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        │                             │                             │
        ▼                             ▼                             ▼
   [DENSE BRANCH]              [LEXICAL BRANCH]              [GRAPH BRANCH]
   Neo4j Vector Search         Okapi BM25 Retrieval         Neo4j 2-Hop Traversal
   via all-MiniLM-L6-v2        (k1=1.5, b=0.75)             via Cypher Matching
        │                             │                             │
        ▼                             ▼                             ▼
Top-K Vector Candidates      Top-K BM25 Candidates         Relational Triplets
 (Rank 1..N)                  (Rank 1..N)                   & Connected Chunks
        │                             │                             │
        └──────────────┬──────────────┘                             │
                       │                                            │
                       ▼                                            │
        ┌─────────────────────────────┐                             │
        │ Reciprocal Rank Fusion(RRF) │                             │
        │   RRF(d) = Σ 1 / (60 + r)   │                             │
        └──────────────┬──────────────┘                             │
                       │                                            │
                       ▼                                            │
             Top Fused Text Chunks                                  │
                       │                                            │
                       └──────────────────────┬─────────────────────┘
                                              │
                                              ▼
                                 ┌─────────────────────────────┐
                                 │ Integrated Context Builder  │
                                 │ • Graph Facts (Triplets)    │
                                 │ • Evidence 1..3 (Fused)     │
                                 └──────────────┬──────────────┘
                                                │
                                                ▼
                                 ┌─────────────────────────────┐
                                 │ google/flan-t5-small LLM    │
                                 └──────────────┬──────────────┘
                                                │
                                                ▼
                                   Grounded Natural Answer
                                 (+ Multi-Modal Citations)
```

### Reciprocal Rank Fusion (RRF) Formulation:
Implemented in `backend/app/rag/hybrid_rag/service.py` (`reciprocal_rank_fusion`):
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_m(d)}$$
where $k = 60$. RRF scores candidates without requiring arbitrary score calibration or normalization between unbounded BM25 scores and cosine distances.

---

# 10. VectorRAG vs. GraphRAG vs. HybridRAG

| Feature / Dimension | VectorRAG | GraphRAG | HybridRAG |
| :--- | :--- | :--- | :--- |
| **Primary Data Representation** | 384-dimensional dense vectors | Entities, relations, property graph | Dense vectors + inverted index + graph triplets |
| **Database / Store** | Neo4j Native Vector Index (`literature_vector_dev`) | Neo4j Property Graph Store (`:Entity`, `:Chunk`) | Neo4j Vector + In-Memory BM25 + Neo4j Graph |
| **Retrieval Mechanism** | Approximate Nearest Neighbor (Cosine) | 2-Hop Cypher Path Traversal | RRF (Dense + BM25) + Graph Triplet Merging |
| **Semantic Matching** | ✅ Strong (continuous embeddings) | ⚠️ Moderate (limited to entity keywords) | ✅ Strongest (semantic + lexical overlap) |
| **Exact Keyword Matching** | ⚠️ Weak (susceptible to vector drift) | ⚠️ Moderate | ✅ Strongest (Okapi BM25 $k_1=1.5, b=0.75$) |
| **Relational / Multi-Hop** | ❌ None (chunks isolated) | ✅ Strong (explicit path traversals) | ✅ Strong (triplets embedded in context) |
| **Context Sent to LLM** | Concatenated chunk text (`Evidence 1..k`) | Graph facts (`(A)-[r]->(B)`) + chunk text | Graph facts + top RRF fused chunks |
| **Generation Model** | `google/flan-t5-small` | `google/flan-t5-small` | `google/flan-t5-small` |
| **Measured Single-Paper Cosine** | **0.426** (Highest) | 0.283 | 0.383 |
| **Measured Single-Paper Hit@5** | 0.800 | 0.100 | **0.900** (Highest) |
| **Measured Single-Paper MRR** | 0.617 | 0.100 | **0.708** (Highest) |
| **Measured Multi-Paper Cosine** | 0.307 | 0.352 | **0.363** (Highest) |
| **Measured Multi-Paper Hit@5** | 0.600 | 0.400 | **0.700** (Highest) |
| **Measured Multi-Paper MRR** | 0.408 | 0.300 | **0.589** (Highest) |
| **End-to-End Latency** | **~8.0s** (Fast) | **~7.7s** (Fast) | **~15.0s** (Higher due to dual-retrieval) |
| **Primary Advantage** | High throughput, excellent single-paper semantic QA | Discovers explicit relational connections | Highest retrieval recall, robust against ambiguity |
| **Primary Limitation** | Fails on exact terminology and multi-hop questions | Entity extraction density limits pure text recall | Higher latency due to multi-stage retrieval |

---

# 11. Complete Query Execution Flow

### Query: *"What is the main contribution of this paper?"*

```text
1. USER INTERACTION:
   User enters question in QuestionForm.jsx and selects "HybridRAG" mode.
   Clicks "Submit Question".

2. FRONTEND DISPATCH:
   api.js calls queryHybridRAG({ question, paperIds: ["P017"], topK: 5, pathDepth: 2 }).
   Sends HTTP POST to http://localhost:8000/api/rag/hybrid/query.

3. FASTAPI ROUTING:
   api/hybrid_rag.py routes request to HybridRAGService.query().

4. DENSE VECTOR RETRIEVAL:
   VectorRAGService embeds question via sentence-transformers/all-MiniLM-L6-v2.
   Queries Neo4j vector index target literature_vector_dev.
   Returns top-5 vector candidate chunks.

5. BM25 LEXICAL RETRIEVAL:
   HybridRAGService loads raw text of chunks for paper P017 from disk.
   BM25Retriever tokenizes query terms and scores each chunk.
   Returns top-5 BM25 candidate chunks.

6. RECIPROCAL RANK FUSION (RRF):
   Fuses rankings via score = 1/(60 + r_dense) + 1/(60 + r_bm25).
   Selects top-3 fused chunks.

7. GRAPH TRAVERSAL:
   Extracts query keywords -> matches :Entity nodes in Neo4j.
   Traverses 2-hop paths matching paper_id = "P017".
   Extracts relational triplets: e.g., "HybridRAG -[COMBINES]-> VectorRAG".

8. CONTEXT SYNTHESIS:
   Builds context string:
   "Graph facts:
    HybridRAG -[COMBINES]-> VectorRAG
    HybridRAG -[COMBINES]-> GraphRAG

    Evidence 1:
    The paper proposes an end-to-end literature chatbot..."

9. PROMPT FORMATTING & ANTI-LEAKAGE:
   build_grounded_prompt() constructs strict instruction prompt.

10. FLAN-T5 ANSWER GENERATION:
    google/flan-t5-small executes Seq2Seq greedy generation.
    Raw output: "The paper proposes an end-to-end literature review assistant."

11. POST-PROCESSING & VALIDATION:
    clean_and_validate_answer() checks for leaked prompt instructions or chunk IDs.
    Capitalizes and ensures ending punctuation.

12. API RESPONSE:
    FastAPI returns HybridQueryResponse:
    {
      "answer": "The paper proposes an end-to-end literature review assistant.",
      "sources": [{"paper_id": "P017", "chunk_id": "P017_C001", "page": 1, ...}],
      "total_latency_ms": 14940.2
    }

13. UI DISPLAY:
    AnswerPanel.jsx displays synthesized answer.
    SourceList.jsx displays interactive citation pills.
```

---

# 12. Data Transformations: From Raw Bytes to Natural Answers

```text
[PDF Binary Bytes: %PDF-1.4 ...]
       │
       ▼  (Text Extraction via pypdf)
[PageText Objects: {paper_id: 'P017', page: 1, text: '...'}]
       │
       ▼  (LlamaIndex SemanticSplitterNodeParser)
[Chunk Records: {chunk_id: 'P017_C001', section: 'Abstract', text: '...'}]
       │
       ▼  (all-MiniLM-L6-v2 Encoding)
[384-Dimensional Dense Vectors: [-0.043, 0.082, ..., 0.019]]
       │
       ▼  (Neo4j Ingestion)
[Graph Nodes & Vector Indices in Neo4j]
       │
       ▼  (Query Matching)
[Candidate Retrieved Text & Triplets]
       │
       ▼  (Context Construction)
[Formatted Context Blocks: "Evidence 1:\n..."]
       │
       ▼  (Prompt Assembly)
[Model Input Prompt: "Answer the question based on the evidence..."]
       │
       ▼  (FLAN-T5-Small Token Generation)
[Token IDs: [3, 19, 84, 153, 5] -> Decoded Text]
       │
       ▼  (Validation & Cleaning)
[Final Grounded Answer: "The paper evaluates VectorRAG, GraphRAG, and Hybrid RAG."]
```

---

# 13. Evaluation Methodology & Benchmark Setup

### 13.1 What Exactly Was Evaluated?
We conducted an empirical reproduction and comparative evaluation benchmarking **VectorRAG**, **GraphRAG**, and **HybridRAG** across two core operational scenarios:
1. **Single-Paper RAG:** Information retrieval and synthesis constrained strictly to a single paper (Paper `P017`).
2. **Multi-Paper / Database RAG:** Cross-document retrieval and synthesis requiring reasoning across multiple research papers (Papers `P017` and `P022`).

### 13.2 What Dataset Was Used?
- **Retrieval Corpus:** 5 unique research papers (25 repository file entries) containing **422 semantic chunks**, **1,274 Neo4j nodes**, and **3,177 relationships**.
- **Evaluation Benchmark:** 20 curated, ground-truth-annotated QA pairs defined in `backend/app/evaluation/dataset.py`:
  - 10 Single-Paper questions (`SP_001` through `SP_010`) grounded in `P017`.
  - 10 Multi-Paper questions (`MP_001` through `MP_010`) grounded in `P017` and `P022`.

### 13.3 Question & Ground Truth Generation
- Questions were crafted covering diverse academic query types: `methodology`, `factoid`, `comparative`, `architecture`, and `evaluation`.
- Ground truth answers were extracted directly from the peer-reviewed manuscripts by human annotators.
- Each question is mapped to a specific `reference_passage` and exact `relevant_chunk_ids` (e.g., `["P017_C009", "P017_C010"]`) to enable mathematical retrieval rank evaluation.

### 13.4 Automatic vs. Manual Execution
- The evaluation was executed **completely automatically** using our standalone evaluation runner (`python -m app.evaluation.runner` in `backend/app/evaluation/runner.py`).
- Total test executions: **60 live queries** (20 questions $\times$ 3 RAG methods), recording individual latencies, chunk hits, and outputs.

---

# 14. Evaluation Pipeline Flowchart

```text
                     Evaluation Benchmark Dataset
                     (backend/app/evaluation/dataset.py)
                     • 10 Single-Paper QA pairs (P017)
                     • 10 Multi-Paper QA pairs (P017 + P022)
                                  │
                                  ▼
                     For Every Evaluation Sample
                                  │
             ┌────────────────────┼────────────────────┐
             ▼                    ▼                    ▼
        [VectorRAG]          [GraphRAG]          [HybridRAG]
             │                    │                    │
             ▼                    ▼                    ▼
      Retrieved Chunks     Graph Triplets +      Fused RRF Chunks
      & Retrieval Time     Connected Chunks      + Graph Facts
             │                    │                    │
             ▼                    ▼                    ▼
       FLAN-T5-Small        FLAN-T5-Small        FLAN-T5-Small
      Answer Generation    Answer Generation    Answer Generation
             │                    │                    │
             └────────────────────┬────────────────────┘
                                  │
                                  ▼
                   Automated Evaluation Engine
                   (backend/app/evaluation/evaluator.py)
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
  [Answer Metrics]       [Retrieval Metrics]      [System Metrics]
  • Cosine Similarity    • Hit@1, Hit@3, Hit@5    • Embedding Latency
    (MiniLM Embedder)    • Recall@5               • Retrieval Latency
  • Faithfulness Score   • Mean Reciprocal        • Generation Latency
    (Claim Support)        Rank (MRR)             • Total Latency
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  │
                                  ▼
                 Aggregated Statistics & Reporting
                 (backend/app/evaluation/report.py)
                 • evaluation_results.json
                 • evaluation_results.csv
                 • evaluation_report.md
                 • 5 Matplotlib PNG Visualizations
```

---

# 15. Detailed Evaluation Metrics & Mathematical Formulas

### 15.1 Cosine Similarity
- **What It Measures:** Semantic closeness between the generated answer and the ground-truth reference answer.
- **Why It Is Relevant:** Verifies whether the generated answer conveys the same technical meaning as the ground-truth reference, even if different vocabulary is used.
- **Formula:**
  $$\text{Cosine Similarity}(A, B) = \frac{\mathbf{e}_A \cdot \mathbf{e}_B}{\|\mathbf{e}_A\|_2 \|\mathbf{e}_B\|_2}$$
  where $\mathbf{e}_A, \mathbf{e}_B \in \mathbb{R}^{384}$ are embedding vectors computed by `sentence-transformers/all-MiniLM-L6-v2`.
- **Implementation:** `backend/app/evaluation/metrics.py` (`compute_cosine_similarity`).
- **Score Range:** $0.0$ (orthogonal/unrelated) to $1.0$ (identical meaning).

### 15.2 Faithfulness
- **What It Measures:** The proportion of factual claims in the generated answer that are directly supported by the retrieved context (hallucination suppression).
- **Why It Is Relevant:** A RAG system must not generate unsupported claims.
- **Formula:**
  $$\text{Faithfulness} = \frac{|\text{Supported Claims}|}{|\text{Total Claims}|}$$
- **Evaluation Logic:**
  1. The generated response is parsed into atomic claims $\{c_1, \dots, c_m\}$.
  2. Each claim is evaluated against the retrieved context $C$ using token overlap precision and semantic sentence entailment ($\max \text{sim} \ge 0.70$).
  3. **Conservative Refusal Bonus:** If the system explicitly outputs the fallback (*"The available evidence does not provide enough information..."*), faithfulness is scored as **1.0** because zero unsupported assertions were made.
- **Implementation:** `backend/app/evaluation/faithfulness.py` (`evaluate_faithfulness`).

### 15.3 Hit@K ($K \in \{1, 3, 5\}$)
- **What It Measures:** Whether at least one ground-truth chunk appears in the top-$K$ retrieved candidates.
- **Formula:**
  $$\text{Hit@K} = \begin{cases} 1 & \text{if } \mathcal{R}[:K] \cap \mathcal{G} \neq \emptyset \\ 0 & \text{otherwise} \end{cases}$$
  where $\mathcal{R}$ is the retrieved chunk ID list and $\mathcal{G}$ is the ground-truth relevant chunk ID set.
- **Implementation:** `backend/app/evaluation/metrics.py` (`compute_retrieval_metrics`).

### 15.4 Mean Reciprocal Rank (MRR)
- **What It Measures:** How high up in the ranking the first relevant chunk appears.
- **Formula:**
  $$\text{MRR} = \frac{1}{\text{rank}_1}$$
  where $\text{rank}_1$ is the 1-based rank of the first relevant chunk found (0.0 if not found).
- **Implementation:** `backend/app/evaluation/metrics.py` (`compute_retrieval_metrics`).

### 15.5 Latency Breakdown
- **What It Measures:** Execution time in seconds/milliseconds across pipeline stages:
  - $\text{Retrieval Latency} = t_{\text{embed}} + t_{\text{search}}$
  - $\text{Generation Latency} = t_{\text{prompt}} + t_{\text{flan-t5}}$
  - $\text{Total Latency} = t_{\text{retrieval}} + t_{\text{generation}}$

---

# 16. Retrieval Evaluation vs. Generation Evaluation vs. Faithfulness

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        THREE LEVELS OF RAG EVALUATION                  │
├────────────────────────┬───────────────────────────────────────────────┤
│ 1. Retrieval           │ Question: "Did the retriever find the right   │
│    Evaluation          │ chunks?"                                      │
│    (Hit@K, MRR)        │ Evaluates: Retrieved Chunks vs. Ground Truth  │
│                        │ Target Chunks. Independent of the LLM.        │
├────────────────────────┼───────────────────────────────────────────────┤
│ 2. Generation          │ Question: "Did the LLM produce the correct    │
│    Evaluation          │ semantic answer?"                             │
│    (Cosine Similarity) │ Evaluates: Generated Answer vs. Ground Truth  │
│                        │ Reference Answer.                             │
├────────────────────────┼───────────────────────────────────────────────┤
│ 3. Grounding /         │ Question: "Is the answer grounded in the      │
│    Faithfulness        │ evidence, or did the LLM hallucinate?"        │
│    (Faithfulness Score)│ Evaluates: Generated Answer vs. Retrieved     │
│                        │ Context.                                      │
└────────────────────────┴───────────────────────────────────────────────┘
```

---

# 17. Empirical Evaluation Results

These values represent independently measured results from 60 live model query evaluations recorded in `backend/data/evaluation/evaluation_results.json`.

### Table 1: Single-Paper RAG Evaluation (Paper P017)
| Method | Cosine Similarity (Mean ± SD) | Faithfulness (Mean ± SD) | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VectorRAG** | **0.426 ± 0.300** | 0.900 ± 0.316 | 0.500 | 0.800 | 0.800 | 0.617 | **8.01s** |
| **GraphRAG**  | 0.283 ± 0.255 | 0.900 ± 0.316 | 0.100 | 0.100 | 0.100 | 0.100 | **7.68s** |
| **HybridRAG** | 0.383 ± 0.313 | 0.900 ± 0.316 | **0.600** | **0.800** | **0.900** | **0.708** | 14.94s |

### Table 2: Multi-Paper / Database RAG Evaluation (Papers P017 & P022)
| Method | Cosine Similarity (Mean ± SD) | Faithfulness (Mean ± SD) | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VectorRAG** | 0.307 ± 0.235 | **1.000 ± 0.000** | 0.300 | 0.500 | 0.600 | 0.408 | **8.69s** |
| **GraphRAG**  | 0.352 ± 0.170 | **1.000 ± 0.000** | 0.200 | 0.400 | 0.400 | 0.300 | **8.84s** |
| **HybridRAG** | **0.363 ± 0.264** | 0.900 ± 0.316 | **0.500** | **0.600** | **0.700** | **0.589** | 15.95s |

### Table 3: Reproduction Delta Comparison Against Base Paper Table 2
Difference calculated as: $\Delta = \text{Our System} - \text{Base Paper Result}$.

| Method | Metric | Base Paper (Table 2) | Our System (Measured) | Delta ($\Delta$) | Status / Reason |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **VectorRAG** | Single Cosine | 0.670 ± 0.189 | 0.426 ± 0.300 | `-0.244` | Concise FLAN-T5 answers vs verbose GPT-4o-mini reference |
| **VectorRAG** | Single Faithfulness | 0.841 ± 0.137 | 0.900 ± 0.316 | `+0.059` | Anti-hallucination validation and refusal gate |
| **VectorRAG** | Database Cosine | 0.651 ± 0.188 | 0.307 ± 0.235 | `-0.344` | Candidate competition across multi-document corpus |
| **VectorRAG** | Database Faithfulness| 0.830 ± 0.133 | 1.000 ± 0.000 | `+0.170` | Strict conservative fallback on ungrounded queries |
| **GraphRAG**  | Single Cosine | 0.654 ± 0.184 | 0.283 ± 0.255 | `-0.371` | Rule-based entity extraction limitations |
| **GraphRAG**  | Single Faithfulness | 0.785 ± 0.153 | 0.900 ± 0.316 | `+0.115` | Explicit relational evidence constraint |
| **GraphRAG**  | Database Cosine | 0.633 ± 0.174 | 0.352 ± 0.170 | `-0.281` | Graph community path matching across documents |
| **GraphRAG**  | Database Faithfulness| 0.761 ± 0.149 | 1.000 ± 0.000 | `+0.239` | High grounding when graph relationships match |
| **HybridRAG** | Single Cosine | 0.687 ± 0.187 | 0.383 ± 0.313 | `-0.304` | Sentence embedding length sensitivity |
| **HybridRAG** | Single Faithfulness | 0.845 ± 0.119 | 0.900 ± 0.316 | `+0.055` | Triple-modal context grounding |
| **HybridRAG** | Database Cosine | 0.662 ± 0.196 | 0.363 ± 0.264 | `-0.299` | Highest accuracy among local multi-paper models |
| **HybridRAG** | Database Faithfulness| 0.834 ± 0.121 | 0.900 ± 0.316 | `+0.066` | Robust grounded synthesis across multiple papers |

---

# 18. Deep Interpretation of Evaluation Results

### 18.1 Which System Performed Best?
- **For Single-Paper Semantic Match:** **VectorRAG** achieved the highest cosine similarity (**0.426**). When queries target a single isolated paper, dense semantic vectors map directly to the target paragraph without extraneous noise.
- **For Retrieval Ranking & Recall:** **HybridRAG** was the decisive winner across both single-paper (**Hit@5: 0.900, MRR: 0.708**) and multi-paper (**Hit@5: 0.700, MRR: 0.589**).
- **For Multi-Paper Cross-Document QA:** **HybridRAG** achieved the highest cosine similarity (**0.363**) and highest ranking metrics.

### 18.2 Why GraphRAG Showed Weaker Pure Retrieval Metrics
GraphRAG achieved a Hit@5 of 0.100 in single-paper and 0.400 in multi-paper. In local mode, graph entity extraction uses rule-based canonicalization rather than large LLM extractors. While graph paths provide excellent relational validation, standalone keyword graph queries can fail when a question uses abstract concepts (e.g., *"evolutionary paradigms"*) rather than explicit named entities.

### 18.3 Why HybridRAG Outperformed VectorRAG in Multi-Paper QA
In a multi-paper corpus, pure vector search experiences **semantic drift and candidate competition**—chunks from different papers with similar semantic embeddings crowd the top-$k$. HybridRAG uses **Okapi BM25** to enforce exact keyword constraints and **RRF** to balance lexical precision with dense recall, preventing irrelevant chunks from displacing true evidence.

### 18.4 Why Latency Differs
- VectorRAG and GraphRAG require **~8.0 seconds** total latency.
- HybridRAG requires **~15.0 seconds** total latency.
- **Reason:** HybridRAG runs two sequential retrieval passes (Neo4j vector search and Python-level BM25 scoring), applies Reciprocal Rank Fusion, fetches Neo4j graph triplets, and constructs an expanded context.

### 18.5 Core Research Conclusion
> **Defendable Thesis:** *"HybridRAG provides the strongest retrieval-ranking performance within our experimental setup, particularly for multi-paper retrieval, but this comes with increased latency. It is not claimed to be universally superior in every scenario, as VectorRAG is faster and achieves high semantic similarity in single-document settings."*

---

# 19. End-to-End Concrete Worked Example

### Sample Evaluation Query: `SP_001`
- **Question:** *"What are the three RAG methods evaluated in the paper?"*
- **Ground Truth Answer:** *"The paper evaluates VectorRAG, GraphRAG, and Hybrid RAG."*

```text
[STEP 1: User Question Input]
"What are the three RAG methods evaluated in the paper?"

[STEP 2: Query Embedding via all-MiniLM-L6-v2]
Vector: [0.0381, -0.0194, 0.0821, -0.0452, ..., 0.0118] (384 dimensions)

[STEP 3: Neo4j Vector Search]
Matches :LiteratureChunkDev nodes.
Retrieved Chunk: P017_C006 (Distance: 0.284)
Text Excerpt: "...details RAG's evolution through three paradigms: Naive RAG, Advanced RAG, and Modular RAG..."

[STEP 4: BM25 Lexical Search]
Tokenizes: ['what', 'three', 'rag', 'methods', 'evaluated', 'paper']
Top Chunk: P017_C010 (Score: 8.42)
Text Excerpt: "...These three methods form the basis of our experimental framework: VectorRAG, GraphRAG, and Hybrid RAG..."

[STEP 5: Reciprocal Rank Fusion]
P017_C010 ranked #1 in BM25, #2 in Dense -> RRF Score = 1/(60+1) + 1/(60+2) = 0.0325 (Selected)
P017_C006 ranked #1 in Dense, #3 in BM25 -> RRF Score = 0.0323 (Selected)

[STEP 6: Context Sent to Generator]
Evidence 1:
These three methods form the basis of our experimental framework: VectorRAG, GraphRAG, and Hybrid RAG.

Evidence 2:
[3] comprehensively reviewed RAG through three paradigms: Naive RAG, Advanced RAG, and Modular RAG.

[STEP 7: FLAN-T5-Small Prompt & Generation]
Prompt:
Answer the question using the evidence in 1-3 sentences.
Evidence: ...
Question: What are the three RAG methods evaluated in the paper?
Answer:

Model Output: "Naive RAG, Advanced RAG, and Modular RAG."

[STEP 8: Metric Evaluation]
• Cosine Similarity against Ground Truth: 0.5453
• Faithfulness Score: 1.0000 (Claim is fully supported by Evidence 2)
• Hit@1: 1.0 | Hit@5: 1.0 | MRR: 1.0
• Latency: Retrieval 306.7ms | Generation 2012.6ms | Total 9222.2ms
```

---

# 20. Exhaustive Model Usage Directory

| Model Name | Parameter Count | Architecture / Type | Hosting / Execution | Pipeline Stage | Purpose in Project |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`sentence-transformers/all-MiniLM-L6-v2`** | 22.7M | 6-layer BERT Transformer | Local (CPU via HuggingFace) | Document Ingestion | Scores sentence groups during semantic chunking to detect topic boundaries. |
| **`sentence-transformers/all-MiniLM-L6-v2`** | 22.7M | 6-layer BERT Transformer | Local (CPU via HuggingFace) | Vector Indexing | Generates 384-d dense embeddings stored in Neo4j index `literature_vector_dev`. |
| **`sentence-transformers/all-MiniLM-L6-v2`** | 22.7M | 6-layer BERT Transformer | Local (CPU via HuggingFace) | Vector Querying | Encodes runtime user questions into 384-d query vectors. |
| **`sentence-transformers/all-MiniLM-L6-v2`** | 22.7M | 6-layer BERT Transformer | Local (CPU via HuggingFace) | Evaluation | Generates embeddings of generated answers and ground truth answers for Cosine Similarity. |
| **`google/flan-t5-small`** | 80M | Seq2Seq Encoder-Decoder | Local (CPU via HuggingFace) | Answer Generation | Synthesizes final grounded natural-language answers from retrieved context. |

---

# 21. Critical Distinction: AI Models vs. Software Tools

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        AI MODELS vs. SOFTWARE TOOLS                    │
├───────────────────────────────────┬────────────────────────────────────┤
│           AI MODELS               │          SOFTWARE TOOLS            │
│  (Learned Neural Network Weights) │  (Deterministic Algorithms & Infra)│
├───────────────────────────────────┼────────────────────────────────────┤
│ • all-MiniLM-L6-v2                │ • pypdf (PDF parsing library)      │
│   (Distilled Transformer Encoder) │ • LlamaIndex (RAG Orchestration)   │
│ • google/flan-t5-small            │ • Neo4j Database (Graph & Vector)  │
│   (Seq2Seq Instruction Generator) │ • Okapi BM25 (Probabilistic IR)    │
│                                   │ • Reciprocal Rank Fusion (Math)    │
│                                   │ • FastAPI (Web Server Backend)     │
│                                   │ • React / Vite (Web UI Frontend)   │
└───────────────────────────────────┴────────────────────────────────────┘
```

---

# 22. Current Implementation vs. Reference / Previous Configuration

| Aspect | Reference / Base Paper Setup \cite{ghanadian2026base} | Our Active Development Implementation |
| :--- | :--- | :--- |
| **Embedding Model** | `text-embedding-ada-002` (OpenAI Proprietary) | `sentence-transformers/all-MiniLM-L6-v2` (Local Open-Source) |
| **Embedding Dimension** | 1536 dimensions | 384 dimensions |
| **Generation Model** | `GPT-4o-mini` (OpenAI Cloud API) | `google/flan-t5-small` (80M parameters Local Seq2Seq) |
| **Vector Store** | LlamaIndex VectorStore | **Neo4j Native Vector Index** (`literature_vector_dev`) |
| **Lexical Retrieval** | Not implemented in base paper | Okapi BM25 ($k_1=1.5, b=0.75$) |
| **Hybrid Fusion** | Multi-retriever union | Reciprocal Rank Fusion ($k=60$) |
| **Evaluation Dataset**| 560 synthetically generated QA pairs | 20 human-curated, grounded QA pairs |
| **Financial Cost** | Paid per API token | Completely zero-cost / runs offline on CPU |
| **Model Training** | None | **None (Zero training or fine-tuning performed)** |

---

# 23. Comprehensive Viva & Technical Interview Questions & Answers

### Category 1: Architecture & Data Ingestion
**Q1: Explain your complete system architecture from upload to answer.**
> *Answer:* Our system uses a decoupled React frontend and FastAPI backend. When a PDF is uploaded, `pypdf` extracts page text without flattening. LlamaIndex's `SemanticSplitterNodeParser` chunks pages using `all-MiniLM-L6-v2` embeddings based on a 95th percentile distance threshold. Chunks are persisted to disk as JSON and indexed into Neo4j as both 384-dimensional vector embeddings and property graph nodes. At query time, the system dispatches queries to VectorRAG, GraphRAG, or HybridRAG (which fuses vector and BM25 candidates via RRF and enriches them with graph facts). Cleaned evidence is passed to local `google/flan-t5-small`, which generates a concise, grounded answer with source citations.

**Q2: Where is the vector index stored? Does the system use FAISS or Neo4j?**
> *Answer:* While FAISS is frequently used in RAG literature, our active codebase implements vector indexing directly inside **Neo4j Native Vector Index** via LlamaIndex's `Neo4jVectorStore` targeting `literature_vector_dev` on node label `:LiteratureChunkDev` with 384 dimensions and cosine metric. This consolidates both graph relationships and vector embeddings in a single database.

**Q3: How does your semantic chunking work? Why not use fixed-size chunking?**
> *Answer:* Fixed-size chunking (e.g. 512 tokens with 50-token overlap) arbitrarily breaks sentences and splits cohesive concepts across chunk boundaries. We use semantic chunking (`buffer_size=1`, `breakpoint_percentile_threshold=95`). Adjacent sentence groups are embedded using `all-MiniLM-L6-v2`, and chunk breaks are inserted only when the semantic distance between consecutive sentence windows exceeds the 95th percentile of distances across the document, ensuring topical cohesion within each chunk.

### Category 2: AI Models & Training
**Q4: Did you train or fine-tune any AI models in this project?**
> *Answer:* **No.** No model was trained or fine-tuned. The project uses pretrained open-source models (`all-MiniLM-L6-v2` for embeddings and `google/flan-t5-small` for generation). The research paper corpus serves strictly as an external retrieval database.

**Q5: Why did you choose MiniLM-L6-v2 and FLAN-T5-small?**
> *Answer:* To establish a reproducible, zero-cost, privacy-preserving, and lightweight local implementation that can run on standard consumer CPUs without requiring GPUs or cloud API credits. `all-MiniLM-L6-v2` provides excellent semantic representations at 384 dimensions, and `flan-t5-small` provides reliable instruction following with an 80M parameter footprint.

### Category 3: RAG Paradigms & Fusion
**Q6: What is the exact mathematical formula for Reciprocal Rank Fusion (RRF)?**
> *Answer:* $\text{RRF}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$, where $M = \{\text{dense}, \text{bm25}\}$, $k = 60$, and $r_m(d)$ is the 1-based rank position of document $d$ in retriever $m$. RRF is rank-based rather than score-based, which eliminates the need to normalize and calibrate dissimilar scores (such as cosine distances vs unbounded BM25 scores).

**Q7: How does GraphRAG retrieve context in your project?**
> *Answer:* GraphRAG extracts entity keywords from the user question, locates matching `:Entity` nodes in Neo4j, executes a 2-hop Cypher path traversal, formats the retrieved relationships as relational facts (e.g., `(A)-[r]->(B)`), and retrieves the connected source text chunks to pass to the generator.

### Category 4: Evaluation & Results
**Q8: What were your evaluation findings? Which system is best?**
> *Answer:* VectorRAG achieved the highest cosine similarity in single-paper retrieval ($0.426$), while HybridRAG delivered the highest retrieval ranking across both settings (single-paper Hit@5 of $0.900$, MRR of $0.708$; multi-paper Hit@5 of $0.700$, MRR of $0.589$). In multi-paper cross-document retrieval, HybridRAG achieved the highest cosine similarity ($0.363$). HybridRAG provides the strongest retrieval-ranking foundation, particularly for multi-paper retrieval, but incurs higher latency ($15\text{s}$ vs $8\text{s}$).

**Q9: Why are your cosine similarity numbers lower than the base paper?**
> *Answer:* The difference ($0.36$--$0.43$ vs $0.63$--$0.69$) stems from model verbosity and embedding dimensionality. The base paper's ground-truth answers were generated synthetically by `GPT-4o-mini` (producing fluent, verbose, multi-clause paragraphs). Our generator is `flan-t5-small`, which outputs concise, direct factual phrases (e.g., *"Naive RAG, Advanced RAG, and Modular RAG."*). Sentence embeddings penalize length disparity. Furthermore, OpenAI `text-embedding-ada-002` operates in a 1536-dimensional space with higher baseline similarities than 384-dimensional MiniLM embeddings.

**Q10: How did you evaluate Faithfulness?**
> *Answer:* We implemented an automated claim-level support evaluator (`backend/app/evaluation/faithfulness.py`). The generated answer is decomposed into atomic claims, and each claim is checked against the retrieved context for token overlap and semantic entailment ($\text{sim} \ge 0.70$). If the system conservatively outputs the fallback (*"The available evidence does not provide enough information..."*), faithfulness is scored as 1.0 because zero unsupported assertions were hallucinated.

---

# 24. Final Master System Flowchart

```text
                                 [USER INTERACTION]
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
           Upload Research PDF                       Ask Research Question
                    │                                         │
                    ▼                                         ▼
            [React Frontend]                          [React Frontend]
           (PdfUpload Component)                    (QuestionForm Component)
                    │                                         │
                    ▼                                         ▼
           [FastAPI Backend]                         [FastAPI Backend]
       (POST /api/papers/upload)                   (POST /api/rag/*/query)
                    │                                         │
                    ▼                                         ▼
          [PDF Magic Validation]                     [Query Processing]
                    │                                         │
                    ▼                                         ▼
         [pypdf Page Extraction]                  [all-MiniLM-L6-v2 Embedding]
                    │                                         │
                    ▼                                         │
         [Semantic Chunker Engine]                            │
         • all-MiniLM-L6-v2                                   │
         • buffer_size = 1                                    │
         • breakpoint_percentile = 95                         │
                    │                                         │
                    ▼                                         ▼
          [Persistent Disk Write]                    [Multi-Modal Retrieval Engine]
          • data/papers/{id}.pdf                              │
          • data/processed/{id}.json            ┌─────────────┼─────────────┐
          • data/chunks/{id}.json               ▼             ▼             ▼
                    │                       [VectorRAG]   [BM25 Lexical] [GraphRAG]
                    ▼                      Neo4j Vector    Okapi BM25    Neo4j Graph
          [Knowledge Indexing]             (Target: dev)  (k1=1.5,b=0.75)(2-Hop Paths)
          • Neo4j Native Vector Index           │             │             │
            (:LiteratureChunkDev, 384-d)        └──────┬──────┘             │
          • Neo4j Property Graph                       │                    │
            (:Entity, :Chunk, RELATED_TO)              ▼                    │
                    │                             [RRF Fusion]              │
                    │                             (k=60 Rank)               │
                    │                                  │                    │
                    │                                  └──────────┬─────────┘
                    │                                             │
                    │                                             ▼
                    │                                 [Context Builder Engine]
                    │                                 • Graph Facts (Triplets)
                    │                                 • Fused Chunks (Evidence 1..3)
                    │                                             │
                    │                                             ▼
                    │                                 [Prompt & Anti-Leakage Filter]
                    │                                             │
                    │                                             ▼
                    │                                   [google/flan-t5-small]
                    │                                   (80M Seq2Seq Generation)
                    │                                             │
                    │                                             ▼
                    │                                   [Post-Generation Validation]
                    │                                             │
                    │                                             ▼
                    │                                   [Final Grounded Answer]
                    │                                   (+ Interactive Citations)
                    │                                             │
                    └─────────────────────┬───────────────────────┘
                                          │
                                          ▼
                         [Automated Benchmark Evaluation]
                         (backend/app/evaluation/runner.py)
                         • 10 Single-Paper Questions (P017)
                         • 10 Multi-Paper Questions (P017 + P022)
                         • 60 Total Query Executions
                                          │
                  ┌───────────────────────┼───────────────────────┐
                  ▼                       ▼                       ▼
          [Cosine Similarity]       [Faithfulness]       [Retrieval & Latency]
          Mean: 0.283 – 0.426      Mean: 0.900 – 1.000   Hit@5: 0.100 – 0.900
          Dedicated MiniLM         Claim Grounding       MRR: 0.100 – 0.708
                                                         Latency: 7.68s – 15.95s
                                          │
                                          ▼
                             [Exported Result Artifacts]
                             • evaluation_results.json
                             • evaluation_results.csv
                             • evaluation_report.md
                             • 5 Visual Bar Charts (PNG)
```

---

# 25. Final Quick-Reference Viva Cheat Sheet

```text
========================================================================================
                      SMART LITERATURE REVIEW ASSISTANT: VIVA CHEAT SHEET
========================================================================================

PROJECT DEFINITION:
  An open-source, local-first RAG assistant comparing VectorRAG, GraphRAG, and HybridRAG
  for scientific literature question answering without cloud API dependencies.

MODELS USED:
  • Embedding Model:  sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, 22.7M params)
  • Generation Model: google/flan-t5-small (80M parameters, Seq2Seq instruction-tuned)
  • Model Training:   NONE. Pretrained models only. Zero fine-tuning performed.

KNOWLEDGE STORES:
  • Vector Store:     Neo4j Native Vector Index ('literature_vector_dev' on :LiteratureChunkDev)
  • Graph Store:      Neo4j Property Graph (:Entity, :Chunk, [:RELATED_TO], [:MENTIONS])
  • Lexical Store:    Okapi BM25 Index (k1=1.5, b=0.75, tokenized from chunk text)
  • Chunking:         LlamaIndex SemanticSplitterNodeParser (buffer_size=1, threshold=95%)

RETRIEVAL PARADIGMS:
  1. VectorRAG:  Dense vector semantic search using Neo4j vector cosine distance.
  2. GraphRAG:   2-hop Cypher graph traversal over canonicalized entity keywords.
  3. HybridRAG:  Reciprocal Rank Fusion (k=60) of Dense + BM25, enriched with graph facts.

CORPUS & BENCHMARK:
  • Retrieval Corpus: 5 unique research papers (25 repository entries), 422 semantic chunks.
  • Graph Scale:      1,274 nodes (517 entities, 379 chunks, 378 vectors), 3,177 relations.
  • Benchmark Set:    20 curated QA pairs (10 Single-Paper on P017; 10 Multi-Paper on P017+P022).

KEY EMPIRICAL FINDINGS:
  • Single-Paper Cosine Sim:  VectorRAG (0.426) > HybridRAG (0.383) > GraphRAG (0.283)
  • Single-Paper Hit@5:       HybridRAG (0.900) > VectorRAG (0.800) > GraphRAG (0.100)
  • Single-Paper MRR:         HybridRAG (0.708) > VectorRAG (0.617) > GraphRAG (0.100)
  • Multi-Paper Cosine Sim:   HybridRAG (0.363) > GraphRAG (0.352) > VectorRAG (0.307)
  • Multi-Paper Hit@5:        HybridRAG (0.700) > VectorRAG (0.600) > GraphRAG (0.400)
  • Multi-Paper MRR:          HybridRAG (0.589) > VectorRAG (0.408) > GraphRAG (0.300)
  • Measured Faithfulness:    0.900 to 1.000 across all methods (hallucinations suppressed).
  • Latency Trade-Off:        Vector (8.0s) & Graph (7.7s) are fast; Hybrid (15.0s) has dual-pass overhead.

CORE VIVA TAKEAWAY:
  "HybridRAG provides the strongest retrieval-ranking foundation and cross-document robustness,
   particularly for multi-paper queries, but requires increased computational latency."
========================================================================================
```
