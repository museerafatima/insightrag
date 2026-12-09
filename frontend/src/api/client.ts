import type {
  ChatMessageItem,
  DocumentItem,
  HealthStatus,
  InspectorPayload,
  StreamCallbacks,
  UploadDocumentResponse,
} from "../types/rag";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") || "/api";

export async function fetchHealth(signal?: AbortSignal): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`, { signal });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return (await res.json()) as HealthStatus;
}

export async function listDocuments(signal?: AbortSignal): Promise<DocumentItem[]> {
  const res = await fetch(`${API_BASE}/documents`, { signal });
  if (!res.ok) {
    throw new Error(`Failed to fetch documents (${res.status})`);
  }
  return (await res.json()) as DocumentItem[];
}

export async function uploadDocument(file: File): Promise<UploadDocumentResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/documents/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    let detail = `Upload failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (typeof errBody?.detail === "string") {
        detail = errBody.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return (await res.json()) as UploadDocumentResponse;
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw new Error(`Failed to delete document (${res.status})`);
  }
}

export async function streamChatAnswer(
  params: {
    question: string;
    sessionId: string;
    messages: ChatMessageItem[];
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const historyPayload = params.messages
    .filter((m) => !m.isStreaming && !m.error && m.content.trim().length > 0)
    .slice(-12)
    .map((m) => ({
      role: m.role,
      content: m.content,
    }));

  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      question: params.question,
      session_id: params.sessionId,
      history: historyPayload,
    }),
    signal,
  });

  if (!res.ok) {
    let detail = `Chat request failed (${res.status})`;
    try {
      const errJson = await res.json();
      if (typeof errJson?.detail === "string") {
        detail = errJson.detail;
      }
    } catch {
      // Ignore parse failure
    }
    callbacks.onError?.(detail);
    return;
  }

  if (!res.body) {
    callbacks.onError?.("Streaming response body is empty.");
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processEventBlock = (rawBlock: string): void => {
    const lines = rawBlock.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    const jsonStr = dataLines.join("\n");
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(jsonStr) as Record<string, unknown>;
    } catch {
      callbacks.onError?.("Malformed SSE payload received from server.");
      return;
    }

    if (eventName === "metadata") {
      const inspector = parsed.inspector as InspectorPayload | undefined;
      if (inspector) {
        callbacks.onMetadata?.(inspector);
      }
    } else if (eventName === "token") {
      const token = typeof parsed.token === "string" ? parsed.token : "";
      if (token) {
        callbacks.onToken?.(token);
      }
    } else if (eventName === "refusal") {
      const answer = typeof parsed.answer === "string" ? parsed.answer : "";
      const reason = typeof parsed.reason === "string" ? parsed.reason : "Insufficient evidence.";
      callbacks.onRefusal?.(answer, reason);
    } else if (eventName === "done") {
      const finalAnswer = typeof parsed.answer === "string" ? parsed.answer : "";
      const inspector = (parsed.inspector as InspectorPayload | undefined) ?? null;
      const refused = Boolean(parsed.refused);
      callbacks.onDone?.(finalAnswer, inspector, refused);
    } else if (eventName === "error") {
      const msg = typeof parsed.message === "string" ? parsed.message : "Unknown streaming error.";
      callbacks.onError?.(msg);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        if (part.trim()) {
          processEventBlock(part);
        }
      }
    }

    if (buffer.trim()) {
      processEventBlock(buffer);
    }
  } catch (err) {
    if ((err as { name?: string })?.name === "AbortError") {
      return;
    }
    const message = err instanceof Error ? err.message : "Connection interrupted while streaming.";
    callbacks.onError?.(message);
  } finally {
    reader.releaseLock();
  }
}