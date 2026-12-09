import React from "react";
import type { InspectorChunk } from "../types/rag";

interface CitationTextProps {
  text: string;
  chunks: InspectorChunk[];
  highlightedCitationId: string | null;
  onSelectCitation: (citationId: string) => void;
}

const CITATION_SPLIT_RE = /(\[C\d+\])/g;
const CITATION_EXACT_RE = /^\[(C\d+)\]$/;

export const CitationText: React.FC<CitationTextProps> = ({
  text,
  chunks,
  highlightedCitationId,
  onSelectCitation,
}) => {
  const availableIds = new Set(chunks.map((c) => c.citation_id));
  const paragraphs = text.split(/\n{2,}/);

  const renderInlineTokens = (line: string, lineKey: string): React.ReactNode[] => {
    const parts = line.split(CITATION_SPLIT_RE);
    return parts.map((part, idx) => {
      const match = CITATION_EXACT_RE.exec(part);
      if (match) {
        const citId = match[1];
        const isKnown = availableIds.has(citId);
        const isActive = highlightedCitationId === citId;

        return (
          <button
            key={`${lineKey}-cit-${idx}`}
            type="button"
            onClick={() => onSelectCitation(citId)}
            title={
              isKnown
                ? `Inspect source ${citId}`
                : `Citation ${citId} (open Retrieval Inspector)`
            }
            className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold transition cursor-pointer ${
              isActive
                ? "bg-amber-400 text-zinc-950 ring-2 ring-amber-300"
                : isKnown
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/30"
                : "bg-zinc-800 text-zinc-300 border border-zinc-700 hover:bg-zinc-700"
            }`}
          >
            {citId}
          </button>
        );
      }

      const subLines = part.split("\n");
      return (
        <React.Fragment key={`${lineKey}-txt-${idx}`}>
          {subLines.map((sub, sIdx) => (
            <React.Fragment key={`${lineKey}-sub-${idx}-${sIdx}`}>
              {sIdx > 0 && <br />}
              {sub}
            </React.Fragment>
          ))}
        </React.Fragment>
      );
    });
  };

  return (
    <div className="space-y-3 text-sm leading-relaxed text-zinc-100">
      {paragraphs.map((para, pIdx) => (
        <p key={`p-${pIdx}`} className="whitespace-pre-wrap wrap-break-word">
          {renderInlineTokens(para, `p-${pIdx}`)}
        </p>
      ))}
    </div>
  );
};