import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  FileSearch,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  User,
} from "lucide-react";
import type { ChatMessageItem } from "../types/rag";
import { CitationText } from "./CitationText";

interface ChatPanelProps {
  messages: ChatMessageItem[];
  isStreaming: boolean;
  domainName: string;
  activeMessageId: string | null;
  highlightedCitationId: string | null;
  onSendQuestion: (question: string) => void;
  onStopStreaming: () => void;
  onSelectCitation: (messageId: string, citationId: string) => void;
  onInspectMessage: (messageId: string) => void;
}

const STARTER_PROMPTS = [
  "What is the annual leave and PTO accrual policy?",
  "How do I submit a reimbursement for work-related expenses?",
  "What are the rules for remote work or hybrid schedules?",
  "What is the disciplinary procedure for policy violations?",
];

export const ChatPanel: React.FC<ChatPanelProps> = ({
  messages,
  isStreaming,
  domainName,
  activeMessageId,
  highlightedCitationId,
  onSendQuestion,
  onStopStreaming,
  onSelectCitation,
  onInspectMessage,
}) => {
  const [input, setInput] = useState("");
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  const handleSubmit = (e: React.FormEvent): void => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    setInput("");
    onSendQuestion(trimmed);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>): void => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const trimmed = input.trim();
      if (!trimmed || isStreaming) return;
      setInput("");
      onSendQuestion(trimmed);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-zinc-950">
      {/* Messages Stream */}
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        {messages.length === 0 ? (
          <div className="mx-auto flex max-w-2xl flex-col items-center justify-center py-12 text-center">
            <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
              <Sparkles className="h-6 w-6" />
            </div>
            <h2 className="text-xl font-semibold text-zinc-100">{domainName}</h2>
            <p className="mt-2 max-w-md text-sm text-zinc-400">
              Ask grounded policy questions. Every answer uses hybrid dense + BM25 retrieval,
              cross-encoder reranking, and inline citations linked to source chunks.
            </p>
            <div className="mt-6 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => onSendQuestion(prompt)}
                  disabled={isStreaming}
                  className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5 text-left text-xs text-zinc-300 transition hover:border-emerald-500/40 hover:bg-zinc-900 hover:text-zinc-100 disabled:opacity-50 cursor-pointer"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.map((msg) => {
              const isUser = msg.role === "user";
              const isSelectedForInspector = activeMessageId === msg.id;

              return (
                <div
                  key={msg.id}
                  className={`flex gap-3.5 ${isUser ? "justify-end" : "justify-start"}`}
                >
                  {!isUser && (
                    <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 text-emerald-400">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}

                  <div
                    className={`min-w-0 max-w-[85%] rounded-2xl border px-4 py-3.5 ${
                      isUser
                        ? "border-emerald-500/30 bg-emerald-500/10 text-zinc-100"
                        : msg.refused
                        ? "border-amber-500/40 bg-amber-950/20 text-zinc-100"
                        : msg.error
                        ? "border-rose-500/40 bg-rose-950/20 text-rose-200"
                        : isSelectedForInspector
                        ? "border-emerald-500/40 bg-zinc-900/90 text-zinc-100"
                        : "border-zinc-800 bg-zinc-900/60 text-zinc-100"
                    }`}
                  >
                    {isUser ? (
                      <p className="whitespace-pre-wrap text-sm leading-relaxed">{msg.content}</p>
                    ) : msg.error ? (
                      <div className="flex items-start gap-2 text-sm text-rose-300">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                        <span>{msg.error}</span>
                      </div>
                    ) : (
                      <>
                        {msg.refused && (
                          <div className="mb-2.5 inline-flex items-center gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-1 text-xs font-medium text-amber-300">
                            <ShieldAlert className="h-3.5 w-3.5" />
                            <span>Insufficient Policy Evidence — Refused</span>
                          </div>
                        )}

                        {msg.content ? (
                          <CitationText
                            text={msg.content}
                            chunks={msg.inspector?.chunks ?? []}
                            highlightedCitationId={
                              isSelectedForInspector ? highlightedCitationId : null
                            }
                            onSelectCitation={(citId) => onSelectCitation(msg.id, citId)}
                          />
                        ) : msg.isStreaming ? (
                          <div className="flex items-center gap-2 text-xs text-zinc-400">
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                            <span>Retrieving & reranking policy chunks...</span>
                          </div>
                        ) : null}

                        {/* Footer actions & cited pills */}
                        {msg.inspector && (
                          <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/80 pt-2.5 text-xs text-zinc-400">
                            <div className="flex flex-wrap items-center gap-1.5">
                              {msg.inspector.chunks.slice(0, 5).map((ch) => (
                                <button
                                  key={ch.chunk_id}
                                  type="button"
                                  onClick={() => onSelectCitation(msg.id, ch.citation_id)}
                                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] transition cursor-pointer ${
                                    isSelectedForInspector &&
                                    highlightedCitationId === ch.citation_id
                                      ? "bg-amber-400 text-zinc-950 font-semibold"
                                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                                  }`}
                                >
                                  {ch.citation_id}: {ch.source_filename}
                                </button>
                              ))}
                            </div>

                            <button
                              type="button"
                              onClick={() => onInspectMessage(msg.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-800/80 px-2.5 py-1 text-[11px] font-medium text-zinc-200 transition hover:border-emerald-500/50 hover:text-emerald-300 cursor-pointer"
                            >
                              <FileSearch className="h-3.5 w-3.5" />
                              <span>Inspector ({msg.inspector.latencies_ms.end_to_end} ms)</span>
                            </button>
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {isUser && (
                    <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-300">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <div className="border-t border-zinc-800 bg-zinc-900/60 px-4 py-3.5 sm:px-6">
        <form onSubmit={handleSubmit} className="mx-auto flex max-w-3xl items-end gap-2.5">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask an HR policy question (Enter to send, Shift+Enter for new line)..."
            disabled={isStreaming}
            className="max-h-36 min-h-11 flex-1 resize-none rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 focus:border-emerald-500 focus:outline-none disabled:opacity-60"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="inline-flex h-11 items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 text-sm font-medium text-rose-200 transition hover:bg-rose-500/25 cursor-pointer"
            >
              <Square className="h-4 w-4 fill-current" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-emerald-500 px-4 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
            >
              <Send className="h-4 w-4" />
              <span>Send</span>
            </button>
          )}
        </form>
      </div>
    </div>
  );
};