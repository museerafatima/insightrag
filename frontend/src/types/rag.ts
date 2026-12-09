export interface InspectorChunk {
  citation_id: string;
  chunk_id: string;
  document_id: string;
  source_filename: string;
  chunk_index: number;
  section_heading: string | null;
  page_number: number | null;
  text: string;
  dense_score: number | null;
  dense_rank: number | null;
  bm25_score: number | null;
  bm25_rank: number | null;
  rrf_score: number;
  rerank_score: number;
}

export interface EvidenceGateInfo {
  is_sufficient: boolean;
  reason: string;
  top_rerank_score: number | null;
  top_dense_score: number | null;
}

export interface StageLatenciesMs {
  query_rewrite: number;
  dense_search: number;
  bm25_search: number;
  rrf_fusion: number;
  cross_encoder_rerank: number;
  retrieval_total: number;
  llm_generation: number;
  end_to_end: number;
}

export interface CandidateCounts {
  dense_hits: number;
  bm25_hits: number;
  fused_candidates: number;
  reranked_candidates: number;
}

export interface TokenUsageInfo {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated: boolean;
}

export interface InspectorPayload {
  original_query: string;
  rewritten_query: string;
  was_rewritten: boolean;
  refused: boolean;
  refusal_reason: string | null;
  evidence_gate: EvidenceGateInfo;
  chunks: InspectorChunk[];
  cited_chunks: InspectorChunk[];
  latencies_ms: StageLatenciesMs;
  candidate_counts: CandidateCounts;
  token_usage: TokenUsageInfo;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  isStreaming?: boolean;
  refused?: boolean;
  error?: string | null;
  inspector?: InspectorPayload | null;
}

export interface DocumentItem {
  document_id: string;
  source_filename: string;
  chunk_count: number;
  char_count: number;
}

export interface UploadDocumentResponse {
  document_id: string;
  source_filename: string;
  chunks_created: number;
  total_characters: number;
  sections_parsed: number;
  elapsed_ms: number;
  warnings: string[];
}

export interface HealthStatus {
  status: "ok" | "degraded";
  app_name: string;
  domain_name: string;
  qdrant_healthy: boolean;
  bm25_chunks_indexed: number;
  llm_model: string;
  embedding_model: string;
  reranker_model: string;
}

export interface StreamCallbacks {
  onMetadata?: (inspector: InspectorPayload) => void;
  onToken?: (token: string) => void;
  onRefusal?: (answer: string, reason: string) => void;
  onDone?: (finalAnswer: string, inspector: InspectorPayload | null, refused: boolean) => void;
  onError?: (message: string) => void;
}