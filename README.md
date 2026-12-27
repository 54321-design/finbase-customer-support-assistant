# FinBase AI Customer Support Assistant (Grounded RAG)

An enterprise-grade, AI-powered FinTech Customer Support Assistant built with **Retrieval-Augmented Generation (RAG)** over the six official FinBase financial knowledge-base PDFs (`sample_1.pdf` – `sample_6.pdf`).

![FinBase RAG Architecture](./architecture.svg)

---

## 1. Project Title
**FinBase AI Customer Support Assistant** — ARTH Python Full Stack Developer Assignment

## 2. Problem Statement
General-purpose LLM chatbots frequently hallucinate financial percentages, fees, eligibility rules, and SLA timelines from pretrained memory. In regulated FinTech customer support, telling a customer the wrong foreclosure charge or UPI reversal timeline causes legal, financial, and trust failures.

This system replaces guesswork with a **grounded RAG architecture** that:
1. Retrieves official policy clauses from FinBase's six PDF knowledge-base documents.
2. Generates accurate, condition-preserving answers grounded strictly in retrieved context.
3. Attaches verifiable citations built **exclusively from retrieved metadata** (never LLM-invented).
4. Safely abstains when information is unavailable (e.g., 30-year home loans) or when prompt injection is attempted.

## 3. Project Overview
- **Zero-guesswork financial support** across Fixed Deposits & Wealth, Payments & UPI, Credit Cards, Digital Savings Accounts, Personal Loans, and KYC/Compliance & Security.
- **Data-engineering rigor**: Direct inspection of all 151 PDF pages revealed **two critical hidden data bugs** — corrupted rupee symbols emitted as ASCII `'I'` (`0x49`) by PyMuPDF's font CMap, and massive synthetic near-duplicate FAQ/boilerplate flooding (~58% pure redundancy). Both are fixed systematically in `preprocessing.py`.
- **Transparent fallback & LLM portability**: Works out of the box with Google Gemini (`google-genai`), any OpenAI-compatible API (OpenAI/Groq/OpenRouter), or a deterministic **extractive grounded fallback** (when no API key is configured) — clearly surfaced in the UI.

## 4. Features
- **Core RAG Pipeline**: PDF extraction (PyMuPDF + `pdfplumber` tables), cleaning, section/FAQ/table-aware chunking, `all-MiniLM-L6-v2` embeddings, persistent ChromaDB.
- **Hybrid Search (Bonus — High Priority)**: Combines dense cosine similarity (ChromaDB) + sparse lexical BM25 (`rank-bm25`) fused via **Reciprocal Rank Fusion (RRF)**.
- **Soft Metadata Category Routing**: Detects single- and cross-document intents without hiding relevant cross-PDF chunks.
- **Near-Duplicate Deduplication**: Cuts redundant index noise by **58.1%** (`1,010 → 423` chunks) while preserving clause-code provenance.
- **6-Layer Hallucination & Security Safeguards**: Relevance threshold gate, unsupported-product guard, grounded system prompt, metadata-only citations, numerical fidelity verifier, and prompt-injection defense.
- **Conversation Memory & Follow-Up Rewriting (Bonus)**: Resolves elliptical follow-ups (e.g., *"What about senior citizens?"*) into standalone retrieval queries while never using chat history as a source of financial facts.
- **Query Caching & Observability (Bonus)**: Bounded LRU cache for repeated queries + per-response latency & full RAG Pipeline Trace drawer.
- **Interactive Evaluation Dashboard (Bonus)**: Live React dashboard visualizing real ablation studies and all 30 audited Q&A cases from `GET /api/evaluation`.
- **Docker & Render/Vercel Deployment Ready**: Auto-rebuilds persistent ChromaDB on startup if storage is empty.

## 5. Technology Stack
| Layer | Technology | Rationale |
|---|---|---|
| Language | Python 3.12 | Mature AI/ML, PDF, and NLP ecosystem |
| Backend API | FastAPI + Uvicorn + Pydantic v2 | High-performance async REST API with auto OpenAPI docs (`/docs`) |
| PDF Extraction | PyMuPDF (`pymupdf`) + `pdfplumber` | Fast prose extraction + column-aligned table-to-`Key: Value` conversion |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Boundary-aware splitting with overlap (`700 / 100`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Lightweight 384-dim local semantic vectors (no paid embedding API) |
| Vector Store | ChromaDB (Persistent, Cosine Space) | Local persistence, metadata filtering, SHA-256 incremental indexing |
| Lexical Search | `rank-bm25` (`BM25Okapi`) | Exact matching for codes & figures (`U69`, `T+2`, `15H`, `3.49%`) |
| LLM | Google Gemini (`google-genai`) / OpenAI-compatible / Extractive Fallback | Grounded generation with zero vendor lock-in |
| Frontend | React 18 + Vite + Lucide Icons | Fast, responsive FinTech support UI + Evaluation Dashboard |
| Testing | Pytest + FastAPI `TestClient` | Unit + end-to-end API integration tests |
| Deployment | Docker Compose, Render (`render.yaml`), Vercel (`vercel.json`) | One-click reproducible cloud deployment |

## 6. System Architecture
See [`architecture.svg`](./architecture.svg) for the complete offline ingestion and real-time query flow diagram.

## 7. RAG Pipeline Explanation
**A. Offline / Incremental Ingestion** (runs once on startup or via `POST /api/ingest`, **never** per user question):
1. Compute SHA-256 hash per PDF → skip unchanged files; replace only modified files.
2. Extract prose (`pymupdf`) and structured tables (`pdfplumber`) per page.
3. Clean text, repair corrupted rupee glyphs (`■` and CMap `'I'` → `₹`), preserve headings/dates/numbers, collapse near-duplicate FAQs & boilerplate.
4. Chunk using section-aware, FAQ-aware, and table-aware rules with context headers (`[Short Name | Section]`).
5. Generate L2-normalized 384-dim embeddings with `all-MiniLM-L6-v2` and upsert into ChromaDB.
6. Build in-memory `BM25Okapi` index over all stored chunks.

**B. Real-Time Query Flow** (`POST /api/chat`):
1. Prompt-injection detection check.
2. Conversation memory resolves elliptical follow-ups into a standalone query.
3. LRU cache check for standalone first-turn queries.
4. Hybrid retrieval: unrestricted dense search + soft category-routed dense search + BM25 search → RRF fusion → policy-section authority boost → diversity filter → relevance threshold gate.
5. Unsupported-product guard (prevents e.g. *"30-year home loan"* from borrowing personal loan chunks).
6. Grounded generation + numerical fidelity verification (`%` and `₹` figures checked verbatim against context).
7. Citations assembled strictly from retrieved chunk metadata.

## 8. Dataset Description
All six official FinBase PDFs carry **Effective Date: October 1, 2026** (151 total pages):

| File | Category Metadata | Document Code | Subject | Pages |
|---|---|---|---|---|
| `sample_1.pdf` | `fixed_deposits_wealth` | `FB-POL-FDW-2026-V3` | Fixed Deposits, TDS, Mutual Funds, Digital Gold & Exclusions | 25 |
| `sample_2.pdf` | `payments_upi` | `FB-SOP-PAY-2026-V4` | UPI Limits, PIN Reset Cooling Period, Auto-Reversal & Error Codes | 25 |
| `sample_3.pdf` | `credit_cards` | `FB-POL-CC-2026-V5` | Neo / Luxe / Metal Cards, Fees, Cashback, Lounge, MAD & APR | 26 |
| `sample_4.pdf` | `savings_banking` | `FB-POL-SAV-2026-V3` | Zero-Balance Savings, Interest Slabs, ATM & Transfer Limits | 25 |
| `sample_5.pdf` | `personal_loans` | `FB-POL-PL-2026-V4` | Eligibility, CIBIL, APR, Processing Fee, Prepayment & Foreclosure | 26 |
| `sample_6.pdf` | `kyc_security` | `FB-POL-KYC-SEC-2026-V5` | KYC Tiers, OVDs, Video KYC, Dormancy & Zero-Liability Fraud | 25 |

### Data-Quality Discoveries Found During Inspection
1. **Font-CMap Rupee Corruption**: PyMuPDF extracted `₹` (`U+20B9`) as ASCII `'I'` (`0x49`) across all 6 PDFs (41 distinct tokens such as `I50,00,000`, `I1,000`, `I999`, `I1.2L`), whereas OCR emitted `■`. Zero false positives existed across all 151 pages.
2. **Repeated Boilerplate & FAQ Flooding**: Each PDF contains 14–17 repeated operational sections and 100 FAQs (`Q001–Q100`) that are actually 10 unique FAQs repeated 10× with rotating synthetic tags (`PL-01..04`, `Risk Level 1..3`, `node 1..5`).
3. **Internal Cross-Reference Discrepancy**: In `sample_5.pdf`, the policy body places Foreclosure Charges in **Section 6.2** and Part-Prepayment in **Section 6.1**, whereas the FAQ text cross-references "Section 4.2" and "Section 4.1". Keeping canonical policy sections prioritized preserves accurate citations.
4. **Source-PDF Typos**: `sample_4.pdf` Contactless Tap row shows `₹5,00,0` (preserved verbatim rather than silently guessed) and `sample_1.pdf` Table of Contents lists Section 21 which is skipped in the PDF body.

## 9. Document Preprocessing
Implemented in [`backend/app/services/preprocessing.py`](./backend/app/services/preprocessing.py):
- Repairs both `■`/`□`/`\ufffd` and PyMuPDF font-CMap `'I'` before currency amounts into `₹` without altering digits.
- Strips stray markdown artifacts (`**bold**`, `[toc](#anchor)`) and pure page numbers.
- Repairs wrapped line breaks while keeping headings, bullets, and `Key: Value` table rows intact.
- Preserves all percentages, `₹` values, `T+2 business days`, GST clauses, and policy codes.
- Applies **near-duplicate template fingerprinting** (stripping synthetic rotating FAQ footer metadata before SHA-1 hashing) to collapse repeated FAQs & boilerplate while tracking `duplicate_count` and `related_clauses`.

## 10. Chunking Strategy
Implemented in [`backend/app/services/chunking.py`](./backend/app/services/chunking.py):
- **Structured tables** (`pdfplumber`) and **concise FAQ Q&A pairs / exclusion clauses** are kept intact so headers never separate from numbers and questions never separate from answers.
- Longer policy sections use LangChain's `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100, separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""])`.
- Every chunk is prefixed with `[Product Short Name | Section Heading]` for richer semantic embedding and carries metadata: `source`, `document_title`, `document_code`, `effective_date`, `category`, `page`, `section`, `chunk_type`, `clause_id`, `file_hash`, and `duplicate_count`.

## 11. Embedding Model
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalized).
- Loaded once as a singleton in [`embeddings.py`](./backend/app/services/embeddings.py).
- Same model is strictly used for both document indexing and query embedding.
- Zero paid API dependency; fast CPU inference for free-tier cloud hosting.

## 12. Vector Database
- **ChromaDB PersistentClient** (`hnsw:space: cosine`) stored at `backend/vector_store/`.
- **Idempotent Incremental Indexing**: Tracks per-PDF SHA-256 `file_hash` in metadata so unchanged PDFs are never re-embedded on restart.
- Auto-rebuilds seamlessly from `backend/data/*.pdf` if the vector store directory is empty on ephemeral-disk deployments (e.g., Render free tier).

## 13. Retrieval Strategy
Implemented in [`backend/app/services/retriever.py`](./backend/app/services/retriever.py):
- **Dense Vector Search** (ChromaDB cosine similarity, `candidate_k = max(top_k * 3, 12)`).
- **Sparse Lexical Search** (`BM25Okapi` with domain-aware tokenizer preserving `u69`, `t+2`, `3.49%`, `15g`).
- **Soft Metadata Routing**: Detects matching categories (supports multi-category cross-document queries) and merges category-scoped results alongside unrestricted search.
- **Reciprocal Rank Fusion (RRF, k=60)** with small authority boost for primary `policy`/`exclusion` (`1.06×`) and `table` (`1.05×`) chunks over FAQ items.
- **Relevance Threshold Gate** (`SIMILARITY_THRESHOLD=0.35`) + section diversity cap + cross-document coverage guarantee.

## 14. LLM and Prompt Strategy
Implemented in [`backend/app/services/llm_service.py`](./backend/app/services/llm_service.py):
- Temperature `0.0` for deterministic, faithful financial answers.
- Treats both user input and retrieved text strictly as **DATA** (prompt-injection defense).
- Instructs exact preservation of figures, percentages, `₹`, business vs calendar days, GST, and product tiers.
- Supports **Google Gemini** (`google-genai`), **OpenAI-compatible** APIs, and a transparent **Extractive Grounded Fallback** (greedy query-term coverage selector) when no API key is provided.
- Post-generation **numerical fidelity verifier** flags any `%` or `₹` in the answer not found verbatim in retrieved context.

## 15. API Documentation
Interactive Swagger UI is auto-generated at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service banner & links |
| `GET` | `/api/health` | Health status, indexed chunk/doc count, LLM mode, feature flags |
| `POST` | `/api/chat` | Ask a question (`{ question, conversation_id?, category_filter?, top_k? }`) |
| `DELETE` | `/api/chat/{conversation_id}` | Reset session conversation memory |
| `GET` | `/api/documents` | Metadata and chunk counts for all 6 FinBase PDFs |
| `POST` | `/api/ingest?force_rebuild=false` | Trigger incremental or full PDF re-indexing |
| `GET` | `/api/evaluation` | Return measured ablation & 30-question evaluation JSON |
| `GET` | `/api/source/{filename}/{page}` | Inspect indexed chunks for a specific PDF page |

## 16. Installation Instructions
```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd finbase-customer-support-assistant
```
**Backend setup:**
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Optional: add your free Gemini API key to LLM_API_KEY in backend/.env
```
**Frontend setup:**
```bash
cd ../frontend
npm install
cp .env.example .env
```

## 17. Environment Variables
See [`backend/.env.example`](./backend/.env.example) and [`frontend/.env.example`](./frontend/.env.example). Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, or `extractive` |
| `LLM_API_KEY` | *(empty)* | API key (empty → grounded extractive fallback) |
| `LLM_MODEL` | `gemini-2.5-flash` | LLM model name |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Optional OpenAI-compatible base URL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `VECTOR_DB_PATH` | `./vector_store` | Persistent ChromaDB directory |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `100` | LangChain splitter params |
| `TOP_K` | `4` | Default retrieved chunks per query |
| `ENABLE_HYBRID_SEARCH` | `true` | Dense + BM25 RRF |
| `ENABLE_DEDUPLICATION` | `true` | Near-duplicate collapsing |
| `SIMILARITY_THRESHOLD` | `0.35` | Relevance gating threshold |
| `FRONTEND_URL` | `http://localhost:5173` | Allowed CORS origin(s) in production |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend API URL for React build |

## 18. Running the Backend
```bash
cd backend
venv\Scripts\activate
uvicorn app.main:app --reload
# API: http://127.0.0.1:8000 | Docs: http://127.0.0.1:8000/docs
```

## 19. Running the Frontend
```bash
cd frontend
npm run dev
# UI: http://localhost:5173
```
Or run everything together via Docker:
```bash
docker compose up --build
```

## 20. Evaluation Methodology
- Dataset: [`backend/app/evaluation/test_questions.json`](./backend/app/evaluation/test_questions.json) — **30 curated questions** covering all 8 required question types: *direct factual, numerical, conditional, comparison, multi-condition, cross-document, paraphrased, and unanswerable*.
- Metrics: **Precision@K**, **Recall@K**, **MRR**, **Chunk Diversity** (unique sections / K), **Citation Accuracy**, **Answer Value Accuracy**, **Groundedness Rate**, **Abstention Accuracy**, **Hallucination Rate**, and **Latency**.
- Re-run anytime:
```bash
cd backend
python -m app.evaluation.evaluate
```

## 21. Evaluation Results *(Actual Measured Results)*
Measured on the actual six FinBase PDFs with `all-MiniLM-L6-v2`, `chunk_size=700`, `chunk_overlap=100` (full JSON in [`eval_results.json`](./backend/app/evaluation/eval_results.json)):

### Deduplication Impact
- Raw chunks without deduplication: **1,010**
- Deduplicated chunks (canonical FAQs & boilerplate): **423** (**58.1% reduction** in redundant index size & embedding cost)

### Ablation Comparison (28 Answerable Queries)
| Configuration | Indexed Chunks | Precision@K | Recall@K | MRR | Diversity | Avg Latency |
|---|---|---|---|---|---|---|
| Naive Baseline (No Dedup + Dense, K=4) | 1,010 | 0.955 | 0.946 | 0.964 | 0.991* | 73.58 ms |
| Dedup + Dense Only (K=4) | 423 | 0.848 | **1.000** | 0.982 | 0.938 | 105.87 ms |
| Proposed (Dedup + Hybrid RRF + Routing, K=3) | 423 | **0.964** | **1.000** | **1.000** | 0.941 | 189.13 ms |
| **Proposed (Dedup + Hybrid RRF + Routing, K=4)** *(Production)* | 423 | **0.938** | **1.000** | **1.000** | 0.946 | 158.35 ms |
| Proposed (Dedup + Hybrid RRF + Routing, K=5) | 423 | 0.914 | **1.000** | **1.000** | 0.929 | 161.39 ms |

*\*Naive baseline diversity appears high solely because each duplicate FAQ carries a distinct label (`Q007`, `Q017`, `Q027`) even though the body text is identical.*

### End-to-End Evaluation Summary (30 Questions, Live `gemini` Mode)
| Metric | Measured Result |
|---|---|
| End-to-End Pass Rate | **93.3% (28 / 30)** |
| Answer Value Accuracy (Answerable) | **92.9% (26 / 28)** |
| Citation Accuracy (Source PDFs) | **96.4% (27 / 28)** |
| Abstention Accuracy (Out-of-Domain) | **100.0% (2 / 2)** |
| Groundedness Rate (Automated Numeric Check) | **100.0%** |
| Hallucination Rate | **0.0%** |
| Numerical Verification Warnings | **0** |

> **Honest Note:** This benchmark is a compact 30-question evaluation set (including 2 unanswerable queries) with automated PDF-level citation and verbatim value verification. A production release should expand to 100+ human-audited questions with section-level scoring and LLM-as-a-judge cross-checks. Note also that the false-positive abstention on cross-document `Q28` (where Gemini wrote a full answer with a minor trailing caveat) was fixed in the latest commit after this run.

### Iterative Improvements Made After Testing
1. **FAQ-Core Deduplication**: Catching rotating synthetic tags (`PL-01..04`, `Risk Level 1..3`) reduced noise from 1,010 → **423 chunks (58.1% reduction)** and raised Recall@4 from `0.946 → 1.000`.
2. **Dual Font-CMap Rupee Repair**: Discovered `₹` emitted as ASCII `'I'` (`0x49`) by PyMuPDF prose extraction and `'n'` (`0x6e`) by `pdfplumber` table extraction across all 6 PDFs — restored cleanly without altering digits.
3. **Follow-Up Tier Substitution & False-Abstention Guard**: Improved contrast follow-ups (e.g., *"and what about the metal card?"* → *"What is the annual fee for the FinBase Metal card?"*) and prevented trailing caveats from hiding citations on complete answers.
4. **Singleton Gemini Client**: Cached `genai.Client` with one-time retry on closed HTTP clients for reliable cloud serving.

### Automated Tests
```bash
pytest tests/ -v
```
Covers unit tests (preprocessing, rupee repair, table formatting, deduplication, chunking, tokenizer, routing, memory rewriting, safeguards) and full FastAPI `TestClient` integration tests.

## 22. Deployment URL
Deployment configs are pre-wired:
- **Backend (Render)**: [`render.yaml`](./render.yaml) + [`backend/Dockerfile`](./backend/Dockerfile)
- **Frontend (Vercel)**: [`frontend/vercel.json`](./frontend/vercel.json)
- **Local / VM Docker**: [`docker-compose.yml`](./docker-compose.yml)

> Add your deployed URLs here after publishing:
> - Frontend: `<YOUR_VERCEL_URL>`
> - Backend API Docs: `<YOUR_RENDER_URL>/docs`

## 23. Limitations
- In `extractive_fallback` mode (without an LLM API key), 2/30 questions (`Q01`, `Q25`) were marked `Partial` because verbatim sentence selection missed secondary clauses that an LLM (like Gemini) synthesizes naturally from the already-retrieved 100%-recall context.
- 423 chunks remain after deduplication because operational tables embed unique incrementing row IDs (`PAY-ERR-401..2004`); intentionally conservative fingerprinting avoids collapsing genuinely distinct clauses.
- Conversation memory is stored in-memory (resets on server restart).
- First query cold start loads the SentenceTransformer weights once (~150 ms steady-state CPU latency afterward).

## 24. Future Improvements
- Add a lightweight **Cross-Encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) after RRF for further Precision@K gains.
- Persist conversation sessions in **Redis / PostgreSQL**.
- Implement **SSE token streaming** in FastAPI + React for LLM mode.
- Add **LLM-as-a-judge + human review** tracking inside the Evaluation Dashboard.
- Support automated **table-anomaly linting** (flagging typos like `₹5,00,0` in `sample_4.pdf`) during ingestion.
