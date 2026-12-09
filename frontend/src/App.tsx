import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Database,
  FileText,
  PanelRightOpen,
  Plus,
  Upload,
} from "lucide-react";
import { fetchHealth, listDocuments, streamChatAnswer } from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { RetrievalInspector } from "./components/RetrievalInspector";
import { UploadModal } from "./components/UploadModal";
import type {
  ChatMessageItem,
  DocumentItem,
  HealthStatus,
  InspectorPayload,
} from "./types/rag";

function createSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `sess_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `sess_${Date.now().toString(36)}`;
}

function makeId(prefix: string): string {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

export function App() {
  const [sessionId, setSessionId] = useState<string>(() => createSessionId());
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isUploadOpen, setIsUploadOpen] = useState(false);
  const [isInspectorOpen, setIsInspectorOpen] = useState(true);
  const [activeInspectorMsgId, setActiveInspectorMsgId] = useState<string | null>(null);
  const [highlightedCitationId, setHighlightedCitationId] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [healthRes, docsRes] = await Promise.all([
        fetchHealth(),
        listDocuments(),
      ]);
      setHealth(healthRes);
      setDocuments(docsRes);
    } catch {
      // Backend may still be starting; keep prior state
    }
  }, []);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  const activeInspector: InspectorPayload | null = useMemo(() => {
    if (activeInspectorMsgId) {
      const found = messages.find((m) => m.id === activeInspectorMsgId);
      if (found?.inspector) return found.inspector;
    }
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].inspector) {
        return messages[i].inspector ?? null;
      }
    }
    return null;
  }, [messages, activeInspectorMsgId]);

  const handleSendQuestion = useCallback(
    (question: string) => {
      if (isStreaming) return;

      const userMsg: ChatMessageItem = {
        id: makeId("usr"),
        role: "user",
        content: question,
      };
      const assistantMsgId = makeId("ast");
      const assistantPlaceholder: ChatMessageItem = {
        id: assistantMsgId,
        role: "assistant",
        content: "",
        isStreaming: true,
        refused: false,
        error: null,
        inspector: null,
      };

      const priorHistory = messages;
      setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
      setActiveInspectorMsgId(assistantMsgId);
      setHighlightedCitationId(null);
      setIsStreaming(true);

      const controller = new AbortController();
      abortControllerRef.current = controller;

      void streamChatAnswer(
        {
          question,
          sessionId,
          messages: priorHistory,
        },
        {
          onMetadata: (inspector) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, inspector } : m))
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, content: m.content + token } : m
              )
            );
          },
          onRefusal: (answer) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, content: answer, refused: true, isStreaming: false }
                  : m
              )
            );
          },
          onDone: (finalAnswer, inspector, refused) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      content: finalAnswer || m.content,
                      inspector: inspector ?? m.inspector,
                      refused,
                      isStreaming: false,
                    }
                  : m
              )
            );
            setIsStreaming(false);
            abortControllerRef.current = null;
          },
          onError: (errMsg) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, error: errMsg, isStreaming: false }
                  : m
              )
            );
            setIsStreaming(false);
            abortControllerRef.current = null;
          },
        },
        controller.signal
      );
    },
    [isStreaming, messages, sessionId]
  );

  const handleStopStreaming = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m))
    );
  }, []);

  const handleSelectCitation = useCallback((messageId: string, citationId: string) => {
    setActiveInspectorMsgId(messageId);
    setHighlightedCitationId(citationId);
    setIsInspectorOpen(true);
  }, []);

  const handleInspectMessage = useCallback((messageId: string) => {
    setActiveInspectorMsgId(messageId);
    setIsInspectorOpen(true);
  }, []);

  const handleNewChat = useCallback(() => {
    if (isStreaming) {
      abortControllerRef.current?.abort();
      setIsStreaming(false);
    }
    setMessages([]);
    setActiveInspectorMsgId(null);
    setHighlightedCitationId(null);
    setSessionId(createSessionId());
  }, [isStreaming]);

  const domainName = health?.domain_name ?? "HR Policies & Employee Handbook";

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-zinc-950 text-zinc-100">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 bg-zinc-900/80 px-4 py-2.5 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500 font-mono text-sm font-bold text-zinc-950">
            IR
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                InsightRAG
              </h1>
              <span className="rounded-full border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300">
                {domainName}
              </span>
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-400">
              <span className="inline-flex items-center gap-1">
                <span
                  className={`h-2 w-2 rounded-full ${
                    health?.qdrant_healthy ? "bg-emerald-400" : "bg-amber-400"
                  }`}
                />
                Qdrant {health?.qdrant_healthy ? "Ready" : "Check"}
              </span>
              <span>•</span>
              <span className="inline-flex items-center gap-1">
                <Database className="h-3 w-3" />
                {health?.bm25_chunks_indexed ?? 0} chunks
              </span>
              {health?.llm_model && (
                <>
                  <span className="hidden sm:inline">•</span>
                  <span className="hidden sm:inline">{health.llm_model}</span>
                </>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800/80 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700 cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>New Chat</span>
          </button>

          <button
            type="button"
            onClick={() => setIsUploadOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/25 cursor-pointer"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Docs</span>
            <span className="inline-flex items-center gap-0.5 rounded bg-emerald-500/20 px-1.5 py-0.2 font-mono text-[11px]">
              <FileText className="h-3 w-3" />
              {documents.length}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setIsInspectorOpen((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
              isInspectorOpen
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-zinc-700 bg-zinc-800/80 text-zinc-300 hover:bg-zinc-700"
            }`}
          >
            <PanelRightOpen className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Inspector</span>
          </button>
        </div>
      </header>

      {/* Main Split Workspace */}
      <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <div className="min-h-0 flex-1">
          <ChatPanel
            messages={messages}
            isStreaming={isStreaming}
            domainName={domainName}
            activeMessageId={activeInspectorMsgId}
            highlightedCitationId={highlightedCitationId}
            onSendQuestion={handleSendQuestion}
            onStopStreaming={handleStopStreaming}
            onSelectCitation={handleSelectCitation}
            onInspectMessage={handleInspectMessage}
          />
        </div>

        <RetrievalInspector
          isOpen={isInspectorOpen}
          inspector={activeInspector}
          highlightedCitationId={highlightedCitationId}
          onHighlightCitation={setHighlightedCitationId}
          onClose={() => setIsInspectorOpen(false)}
        />
      </main>

      {/* Document Upload & Management Modal */}
      <UploadModal
        isOpen={isUploadOpen}
        documents={documents}
        onClose={() => setIsUploadOpen(false)}
        onDocumentsChanged={refreshWorkspace}
      />
    </div>
  );
}

export default App;