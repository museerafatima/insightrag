# InsightRAG — HR Policy & Employee Handbook Assistant

InsightRAG is a modular Retrieval-Augmented Generation (RAG) application for **HR Policies & Employee Handbooks**, built with **FastAPI**, **React + Vite + Tailwind CSS**, **PostgreSQL (`pgvector`)** managed via **pgAdmin**, persistent **BM25** lexical search, **Reciprocal Rank Fusion (RRF)**, cross-encoder reranking, evidence confidence gating, prompt-injection isolation, and Server-Sent Events (SSE) streaming with interactive citations.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["React + Vite + Tailwind UI"]
        UI["Chat Panel + Inline Citations [C1]"]
        INS["Retrieval Inspector & Telemetry"]
        DOCUI["Document Upload & Management"]
    end

    subgraph API["FastAPI Backend"]
        ROUTES["/health, /documents, /chat/stream (SSE)"]
        ING["Parsers + Structure-Aware Chunker"]
        RW["Follow-Up Query Rewriter"]
        GATE["Evidence Confidence Gate"]
        SAN["Prompt Injection Sanitizer & Envelopes"]
    end

    subgraph Stores["Hybrid Storage & Models"]
        PG["PostgreSQL + pgvector (via pgAdmin)"]
        BM25["Persistent BM25 Index (bm25_index.pkl)"]
        EMB["BAAI/bge-small-en-v1.5 (Dense)"]
        RERANK["BAAI/bge-reranker-base (Cross-Encoder)"]
        LLM["OpenAI-Compatible Chat LLM"]
    end

    DOCUI --> ROUTES --> ING
    ING --> EMB --> PG
    ING --> BM25

    UI --> ROUTES --> RW --> EMB & BM25
    EMB --> PG
    BM25 --> FUSE["Reciprocal Rank Fusion (RRF)"]
    PG --> FUSE
    FUSE --> RERANK --> GATE
    GATE -->|Sufficient| SAN --> LLM --> UI
    GATE -->|Insufficient| UI
    GATE --> INS