import React, { useEffect, useRef } from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  Cpu,
  Layers,
  Search,
  ShieldX,
  X,
} from "lucide-react";
import type { InspectorPayload } from "../types/rag";

interface RetrievalInspectorProps {
  isOpen: boolean;
  inspector: InspectorPayload | null;
  highlightedCitationId: string | null;
  onHighlightCitation: (citationId: string | null) => void;
  onClose: () => void;
}

export const RetrievalInspector: React.FC<RetrievalInspectorProps> = ({
  isOpen,
  inspector,
  highlightedCitationId,
  onHighlightCitation,
  onClose,
}) => {
  const chunkRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (!isOpen || !highlightedCitationId) return;
    const el = chunkRefs.current[highlightedCitationId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [isOpen, highlightedCitationId, inspector]);

  if (!isOpen) return null;

  return (
    <aside className="flex h-full w-full flex-col border-l border-zinc-800 bg-zinc-900/95 lg:w-107.5 xl:w-115">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3.5">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold text-zinc-100">Retrieval Inspector</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close Retrieval Inspector"
          className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {!inspector ? (
        <div className="flex flex-1 flex-col items-center justify-center px-6 text-center text-sm text-zinc-400">
          <Layers className="mb-2.5 h-7 w-7 text-zinc-600" />
          <p>Send a message or click a citation pill to inspect retrieval telemetry.</p>
        </div>
      ) : (
        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {/* Query Rewriting */}
          <section className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                <Search className="h-3.5 w-3.5 text-emerald-400" />
                Query Rewriting
              </span>
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                  inspector.was_rewritten
                    ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                    : "bg-zinc-800 text-zinc-400"
                }`}
              >
                {inspector.was_rewritten ? "Rewritten" : "Direct"}
              </span>
            </div>
            <div className="space-y-2 text-xs">
              <div>
                <span className="text-zinc-500">Original: </span>
                <span className="text-zinc-300">{inspector.original_query}</span>
              </div>
              <div>
                <span className="text-zinc-500">Search Query: </span>
                <span className="font-medium text-emerald-300">{inspector.rewritten_query}</span>
              </div>
            </div>
          </section>

          {/* Evidence Gate */}
          <section className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Evidence Gate
              </span>
              {inspector.evidence_gate.is_sufficient ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Passed
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300">
                  <ShieldX className="h-3.5 w-3.5" />
                  Refused
                </span>
              )}
            </div>
            <p className="mt-1.5 text-xs text-zinc-300">{inspector.evidence_gate.reason}</p>
            <div className="mt-2.5 flex gap-4 font-mono text-[11px] text-zinc-400">
              <span>
                Top Rerank:{" "}
                <strong className="text-zinc-200">
                  {inspector.evidence_gate.top_rerank_score !== null
                    ? inspector.evidence_gate.top_rerank_score.toFixed(4)
                    : "N/A"}
                </strong>
              </span>
              <span>
                Top Dense:{" "}
                <strong className="text-zinc-200">
                  {inspector.evidence_gate.top_dense_score !== null
                    ? inspector.evidence_gate.top_dense_score.toFixed(4)
                    : "N/A"}
                </strong>
              </span>
            </div>
          </section>

          {/* Stage Latencies & Token Usage */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <section className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                <Clock className="h-3.5 w-3.5 text-sky-400" />
                Latency (ms)
              </div>
              <dl className="space-y-1 font-mono text-xs">
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Rewrite</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.query_rewrite}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Dense</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.dense_search}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">BM25</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.bm25_search}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">RRF Fusion</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.rrf_fusion}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Rerank</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.cross_encoder_rerank}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">LLM Stream</dt>
                  <dd className="text-zinc-200">{inspector.latencies_ms.llm_generation}</dd>
                </div>
                <div className="flex justify-between border-t border-zinc-800 pt-1 font-semibold">
                  <dt className="text-emerald-400">Total</dt>
                  <dd className="text-emerald-300">{inspector.latencies_ms.end_to_end}</dd>
                </div>
              </dl>
            </section>

            <section className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3.5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                <Cpu className="h-3.5 w-3.5 text-amber-400" />
                Tokens & Counts
              </div>
              <dl className="space-y-1 font-mono text-xs">
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Prompt</dt>
                  <dd className="text-zinc-200">{inspector.token_usage.prompt_tokens}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Completion</dt>
                  <dd className="text-zinc-200">{inspector.token_usage.completion_tokens}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Total Tokens</dt>
                  <dd className="text-zinc-200">{inspector.token_usage.total_tokens}</dd>
                </div>
                <div className="flex justify-between border-t border-zinc-800 pt-1">
                  <dt className="text-zinc-400">Dense / BM25</dt>
                  <dd className="text-zinc-200">
                    {inspector.candidate_counts.dense_hits}/{inspector.candidate_counts.bm25_hits}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">RRF Fused</dt>
                  <dd className="text-zinc-200">{inspector.candidate_counts.fused_candidates}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-zinc-400">Source</dt>
                  <dd className="text-zinc-400">
                    {inspector.token_usage.estimated ? "est." : "api"}
                  </dd>
                </div>
              </dl>
            </section>
          </div>

          {/* Retrieved & Reranked Chunks */}
          <section className="space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Retrieved Chunks ({inspector.chunks.length})
            </h3>

            {inspector.chunks.map((chunk) => {
              const isHighlighted = highlightedCitationId === chunk.citation_id;
              return (
                <div
                  key={chunk.chunk_id}
                  ref={(el) => {
                    chunkRefs.current[chunk.citation_id] = el;
                  }}
                  onClick={() =>
                    onHighlightCitation(isHighlighted ? null : chunk.citation_id)
                  }
                  className={`rounded-xl border p-3.5 transition cursor-pointer ${
                    isHighlighted
                      ? "border-amber-400 bg-amber-500/10 ring-1 ring-amber-400/60"
                      : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-xs font-bold ${
                          isHighlighted
                            ? "bg-amber-400 text-zinc-950"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {chunk.citation_id}
                      </span>
                      <span className="truncate text-xs font-medium text-zinc-200">
                        {chunk.source_filename}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-zinc-400">
                      #{chunk.chunk_index}
                    </span>
                  </div>

                  {(chunk.section_heading || chunk.page_number !== null) && (
                    <div className="mt-1.5 text-[11px] text-zinc-400">
                      {chunk.section_heading ? `Section: ${chunk.section_heading}` : ""}
                      {chunk.section_heading && chunk.page_number !== null ? " • " : ""}
                      {chunk.page_number !== null ? `Page ${chunk.page_number}` : ""}
                    </div>
                  )}

                  {/* Scores Before & After Reranking */}
                  <div className="mt-2.5 grid grid-cols-3 gap-1.5 rounded-lg bg-zinc-900/90 p-2 font-mono text-[11px]">
                    <div>
                      <div className="text-[10px] text-zinc-500">Dense</div>
                      <div className="text-zinc-200">
                        {chunk.dense_score !== null ? chunk.dense_score.toFixed(3) : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-zinc-500">RRF (Pre)</div>
                      <div className="text-zinc-200">{chunk.rrf_score.toFixed(4)}</div>
                    </div>
                    <div>
                      <div className="text-[10px] text-emerald-400">Rerank (Post)</div>
                      <div className="font-semibold text-emerald-300">
                        {chunk.rerank_score.toFixed(4)}
                      </div>
                    </div>
                  </div>

                  <p className="mt-2.5 whitespace-pre-wrap text-xs leading-relaxed text-zinc-300">
                    {chunk.text}
                  </p>
                </div>
              );
            })}
          </section>
        </div>
      )}
    </aside>
  );
};