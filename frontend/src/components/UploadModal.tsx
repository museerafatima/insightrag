import React, { useRef, useState } from "react";
import { CheckCircle2, FileText, Loader2, Trash2, UploadCloud, X } from "lucide-react";
import { deleteDocument, uploadDocument } from "../api/client";
import type { DocumentItem } from "../types/rag";

interface UploadModalProps {
  isOpen: boolean;
  documents: DocumentItem[];
  onClose: () => void;
  onDocumentsChanged: () => Promise<void>;
}

const ACCEPTED_EXTENSIONS = ".pdf,.docx,.txt,.md";

export const UploadModal: React.FC<UploadModalProps> = ({
  isOpen,
  documents,
  onClose,
  onDocumentsChanged,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>): void => {
    setErrorMessage(null);
    setStatusMessage(null);
    const file = e.target.files?.[0] ?? null;
    setSelectedFile(file);
  };

  const handleUpload = async (e: React.FormEvent): Promise<void> => {
    e.preventDefault();
    if (!selectedFile || uploading) return;

    setUploading(true);
    setErrorMessage(null);
    setStatusMessage(null);

    try {
      const res = await uploadDocument(selectedFile);
      setStatusMessage(
        `Indexed "${res.source_filename}" (${res.chunks_created} chunks in ${res.elapsed_ms} ms).`
      );
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await onDocumentsChanged();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to upload document.");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: string): Promise<void> => {
    if (deletingId) return;
    setDeletingId(docId);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await deleteDocument(docId);
      await onDocumentsChanged();
      setStatusMessage("Removed document from dense and BM25 indexes.");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to delete document.");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-2xl border border-zinc-800 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2">
            <UploadCloud className="h-5 w-5 text-emerald-400" />
            <h2 className="text-base font-semibold text-zinc-100">Policy Documents</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-5 p-5">
          <form onSubmit={handleUpload} className="space-y-3">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-zinc-700 bg-zinc-950/70 px-4 py-6 text-center transition hover:border-emerald-500/50">
              <UploadCloud className="mb-2 h-7 w-7 text-zinc-400" />
              <span className="text-xs font-medium text-zinc-200">
                {selectedFile
                  ? selectedFile.name
                  : "Choose a PDF, DOCX, TXT, or MD file"}
              </span>
              <span className="mt-1 text-[11px] text-zinc-500">
                Structure-aware chunking + local BGE embeddings + BM25 index
              </span>
              <input
                ref={fileInputRef}
                type="file"
                accept={ACCEPTED_EXTENSIONS}
                onChange={handleFileChange}
                className="hidden"
              />
            </label>

            <button
              type="submit"
              disabled={!selectedFile || uploading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
            >
              {uploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Parsing & Indexing...</span>
                </>
              ) : (
                <span>Upload & Index Document</span>
              )}
            </button>
          </form>

          {statusMessage && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-300">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>{statusMessage}</span>
            </div>
          )}

          {errorMessage && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-3.5 py-2.5 text-xs text-rose-300">
              {errorMessage}
            </div>
          )}

          {/* Indexed Documents List */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Indexed Documents ({documents.length})
            </h3>
            {documents.length === 0 ? (
              <p className="rounded-xl border border-zinc-800 bg-zinc-950/50 px-3.5 py-4 text-center text-xs text-zinc-500">
                No documents indexed yet.
              </p>
            ) : (
              <div className="max-h-52 space-y-2 overflow-y-auto pr-1">
                {documents.map((doc) => (
                  <div
                    key={doc.document_id}
                    className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 px-3.5 py-2.5"
                  >
                    <div className="min-w-0 pr-2">
                      <div className="flex items-center gap-2">
                        <FileText className="h-4 w-4 shrink-0 text-emerald-400" />
                        <span className="truncate text-xs font-medium text-zinc-200">
                          {doc.source_filename}
                        </span>
                      </div>
                      <p className="mt-0.5 pl-6 font-mono text-[11px] text-zinc-500">
                        {doc.chunk_count} chunks • {doc.char_count.toLocaleString()} chars
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDelete(doc.document_id)}
                      disabled={deletingId === doc.document_id}
                      aria-label={`Delete ${doc.source_filename}`}
                      className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40 cursor-pointer"
                    >
                      {deletingId === doc.document_id ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Trash2 className="h-4 w-4" />
                      )}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};