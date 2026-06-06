# Multi-Protocol Conversational RAG Engine (IETF Standards Expert)

A production-grade, highly optimized Retrieval-Augmented Generation (RAG) pipeline engineered to parse, index, and reason over layout-dense, complex network protocol documentation. This engine features a custom hybrid retrieval layer, localized cross-encoder reranking, and a structured conversational memory layer designed to eliminate cross-protocol semantic drift.

## Empirical Performance Metrics
Evaluated against a 25-query edge-case matrix uniformly distributed across 5 core networking standards (**RFC 768 (UDP)**, **RFC 791 (IPv4)**, **RFC 792 (ICMPv4)**, **RFC 8200 (IPv6)**, and **RFC 9293 (TCP)**):

* **System Hit Rate @K (Top 5):** `100.00%` (Zero context omission)
* **True Production Baseline MRR:** `0.940` (Dominant Rank-1 precision)

---

## Architectural Breakdown

### 1. Hybrid Multi-Query Retrieval (50/50 Split)
To balance strict keyword compliance with abstract semantic intent, the engine uses a dual-engine lookup executing concurrently over a `ThreadPoolExecutor`:
* **Dense Core:** ChromaDB backed by `nomic-embed-text` embeddings to grasp protocol mechanics and cross-layer state relationships.
* **Sparse Core:** A custom localized BM25 index to isolate structural acronyms, variable boundaries, and strict bitfield flag names (`IHL`, `SYN-SENT`, `RST`, `TTL`).
* **Fusion:** Unified via Reciprocal Rank Fusion (RRF) calibrated to a perfectly weighted 50/50 performance configuration.

### 2. High-Speed Local Reranking (Cross-Encoder)
To eliminate cross-protocol interference (e.g., IPv4 fragmentation rules bleeding into IPv6 lookups), the initial retrieval pass drops a "wide net" ($K=15$). The raw pool is then fed directly into a local deep-learning sequence classifier:
* **Model:** `BAAI/bge-reranker-base` running locally via Hugging Face `transformers` on CPU/GPU.
* **Latency:** Trims chunk-sorting latency from seconds down to **<100ms** compared to naive LLM ranking loops.

### 3. Stateful Memory & Query Reformulation
To resolve pronoun ambiguity across long-form multi-turn chats (e.g., intercepting *"How does it work?"*), a memory layer intercepts inputs. Using a strict **Pydantic Schema Guardrail**, the agent reviews session histories and reformulates questions into standalone technical targets *before* hitting the database. State tracking is completely isolated inside the Python backend via unique session tokens, leaving the Flask layer lean and modular.

---

## 🚀 Installation & Local Setup

### 1. Clone the Repository & Setup Environment
```bash
git clone [https://github.com/Amiad2112/IETF_Protocol_RAG_Engine.git](https://github.com/Amiad2112/IETF_Protocol_RAG_Engine.git)
cd IETF_Protocol_RAG_Engine

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt