import { useRef, useState, type DragEvent, type FormEvent } from "react";

import { formatBytes } from "../citations";
import type { Collection, DocumentItem } from "../types";

interface Props {
  collections: Collection[] | null;
  collection: Collection | null;
  documents: DocumentItem[];
  excluded: ReadonlySet<string>;
  onToggleDocument: (id: string) => void;
  onToggleAllDocuments: () => void;
  uploading: number;
  maxUploadMb: number | null;
  onSelectCollection: (id: string) => void;
  onCreateCollection: (name: string) => Promise<void>;
  onDeleteCollection: (collection: Collection) => void;
  onUpload: (files: File[]) => void;
  onDeleteDocument: (document: DocumentItem) => void;
  onHome: () => void;
}

const STATUS_LABEL: Record<DocumentItem["status"], string> = {
  pending: "Queued",
  processing: "Processing",
  ready: "Ready",
  failed: "Failed",
};

function documentDetail(document: DocumentItem): string {
  if (document.status === "failed") return document.error ?? "Ingestion failed.";
  if (document.status !== "ready") return `${STATUS_LABEL[document.status]}…`;
  const pages = document.page_count === 1 ? "1 page" : `${document.page_count ?? "?"} pages`;
  return `${pages} · ${formatBytes(document.size_bytes)}`;
}

export function Sidebar(props: Props) {
  const { collections, collection, documents } = props;
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  async function submitCollection(event: FormEvent) {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) return;
    await props.onCreateCollection(trimmed);
    setName("");
    setCreating(false);
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    if (collection) props.onUpload(Array.from(event.dataTransfer.files));
  }

  function confirmDelete(what: string, action: () => void) {
    if (window.confirm(`Delete ${what}? This cannot be undone.`)) action();
  }

  const ready = documents.filter((d) => d.status === "ready");
  const allChosen = ready.every((d) => !props.excluded.has(d.id));
  const showForm = creating || collections?.length === 0;

  return (
    <aside className="sidebar">
      <button className="brand" title="Back to the start page" onClick={props.onHome}>
        <img src="/favicon.svg" alt="" width={24} height={24} />
        <span>IntelliQuery</span>
      </button>

      <section className="card">
        <div className="section-title">
          <h2>Collection</h2>
          {!showForm && (
            <button className="link" onClick={() => setCreating(true)}>
              + New
            </button>
          )}
        </div>
        <p className="hint">A folder of PDFs. Questions search only the one selected.</p>
        {collections && collections.length > 0 && (
          <select
            aria-label="Collection"
            value={collection?.id ?? ""}
            onChange={(event) => props.onSelectCollection(event.target.value)}
          >
            {collections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        )}
        {showForm && (
          <form className="row" onSubmit={submitCollection}>
            <input
              autoFocus
              aria-label="New collection name"
              placeholder="Name, e.g. Manuals"
              maxLength={200}
              value={name}
              onChange={(event) => setName(event.target.value)}
            />
            <button type="submit" disabled={!name.trim()}>
              Create
            </button>
            {creating && (
              <button type="button" className="link" onClick={() => setCreating(false)}>
                Cancel
              </button>
            )}
          </form>
        )}
        {collection && (
          <button
            className="link danger"
            onClick={() =>
              confirmDelete(
                `the collection "${collection.name}" with all its documents and conversations`,
                () => props.onDeleteCollection(collection),
              )
            }
          >
            Delete this collection
          </button>
        )}
      </section>

      {collection && (
        <section
          className={dragging ? "documents dragging" : "documents"}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={drop}
        >
          <button className="upload" onClick={() => fileInput.current?.click()}>
            <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
              <path d="M12 16V4M7 9l5-5 5 5M5 20h14" />
            </svg>
            Upload PDF
          </button>
          <input
            ref={fileInput}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            hidden
            onChange={(event) => {
              props.onUpload(Array.from(event.target.files ?? []));
              event.target.value = "";
            }}
          />
          <p className="drop-hint">
            or drop files here
            {props.maxUploadMb ? ` (up to ${props.maxUploadMb} MB each)` : ""}
          </p>
          <div className="section-title">
            <h2>Documents</h2>
          </div>
          {documents.length === 0 && props.uploading === 0 && (
            <p className="hint">No documents yet.</p>
          )}
          {ready.length > 1 && (
            <label className="pick-all">
              <input type="checkbox" checked={allChosen} onChange={props.onToggleAllDocuments} />
              Search all documents
            </label>
          )}
          <ul className="list">
            {documents.map((document) => (
              <li key={document.id} className="item">
                {document.status === "ready" ? (
                  <input
                    type="checkbox"
                    aria-label={`Search ${document.filename}`}
                    checked={!props.excluded.has(document.id)}
                    onChange={() => props.onToggleDocument(document.id)}
                  />
                ) : (
                  <span
                    className={`dot ${document.status}`}
                    title={STATUS_LABEL[document.status]}
                  />
                )}
                <div className="item-text">
                  <span className="item-title" title={document.filename}>
                    {document.filename}
                  </span>
                  <span className={document.status === "failed" ? "item-sub failed" : "item-sub"}>
                    {documentDetail(document)}
                  </span>
                </div>
                <button
                  className="icon danger"
                  title="Delete document"
                  aria-label={`Delete ${document.filename}`}
                  onClick={() =>
                    confirmDelete(`"${document.filename}"`, () => props.onDeleteDocument(document))
                  }
                >
                  ×
                </button>
              </li>
            ))}
            {props.uploading > 0 && (
              <li className="item">
                <span className="dot processing" />
                <span className="item-sub">Uploading {props.uploading}…</span>
              </li>
            )}
          </ul>
        </section>
      )}
    </aside>
  );
}
