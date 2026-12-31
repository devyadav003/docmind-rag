import React, { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";

export default function App() {
  const [docs, setDocs] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [file, setFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState("");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(3);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const fetchDocs = async () => {
    const res = await fetch(`${API}/documents`);
    if (res.ok) setDocs(await res.json());
  };

  useEffect(() => {
    fetchDocs();
  }, []);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;
    setUploadStatus("Uploading & indexing...");
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch(`${API}/documents/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (res.ok) {
      setUploadStatus(`Indexed "${data.filename}" (${data.page_count} pages, ${data.chunks_created} chunks)`);
      setFile(null);
      fetchDocs();
    } else {
      setUploadStatus(`Error: ${data.detail}`);
    }
  };

  const handleDelete = async (id) => {
    await fetch(`${API}/documents/${id}`, { method: "DELETE" });
    if (String(selectedDocId) === String(id)) setSelectedDocId("");
    fetchDocs();
  };

  const handleQuery = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    const body = { query, top_k: Number(topK) };
    if (selectedDocId) body.document_id = Number(selectedDocId);
    const res = await fetch(`${API}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) setResult(await res.json());
    setLoading(false);
  };

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: 24 }}>
      <h1 style={{ marginBottom: 4 }}>DocMind RAG</h1>
      <p style={{ color: "#94a3b8", marginTop: 0 }}>
        Hybrid Search (pgvector + PostgreSQL Full-Text RRF) with Verifiable Page Citations
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: 20, marginTop: 20 }}>
        {/* Left: Upload + Indexed Documents */}
        <div style={{ background: "#1e293b", padding: 16, borderRadius: 10 }}>
          <h3 style={{ marginTop: 0 }}>1. Upload PDF</h3>
          <form onSubmit={handleUpload}>
            <input
              type="file"
              accept=".pdf"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              style={{ width: "100%", marginBottom: 10 }}
            />
            <button
              type="submit"
              style={{ width: "100%", padding: 8, background: "#3b82f6", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
            >
              Index PDF
            </button>
          </form>
          {uploadStatus && <p style={{ fontSize: 12, color: "#38bdf8" }}>{uploadStatus}</p>}

          <h3 style={{ marginTop: 24 }}>Indexed Documents ({docs.length})</h3>
          {docs.length === 0 && <p style={{ fontSize: 13, color: "#94a3b8" }}>No PDFs indexed yet.</p>}
          {docs.map((d) => (
            <div
              key={d.document_id}
              style={{
                background: "#0f172a",
                padding: 10,
                borderRadius: 6,
                marginBottom: 8,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <div style={{ fontSize: 13 }}>
                <strong>{d.filename}</strong>
                <div style={{ color: "#94a3b8", fontSize: 12 }}>
                  {d.page_count} pages · {d.chunk_count} chunks
                </div>
              </div>
              <button
                onClick={() => handleDelete(d.document_id)}
                style={{ background: "#ef4444", color: "#fff", border: "none", borderRadius: 4, padding: "4px 8px", cursor: "pointer", fontSize: 12 }}
              >
                Delete
              </button>
            </div>
          ))}
        </div>

        {/* Right: Query + Grounded Citations */}
        <div style={{ background: "#1e293b", padding: 16, borderRadius: 10 }}>
          <h3 style={{ marginTop: 0 }}>2. Ask Your Documents</h3>
          <form onSubmit={handleQuery} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <input
              type="text"
              placeholder="e.g., What is the Turing Test?"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ padding: 10, borderRadius: 6, border: "1px solid #334155", background: "#0f172a", color: "#fff" }}
            />
            <div style={{ display: "flex", gap: 10 }}>
              <select
                value={selectedDocId}
                onChange={(e) => setSelectedDocId(e.target.value)}
                style={{ flex: 1, padding: 8, borderRadius: 6, background: "#0f172a", color: "#fff", border: "1px solid #334155" }}
              >
                <option value="">All Documents</option>
                {docs.map((d) => (
                  <option key={d.document_id} value={d.document_id}>
                    {d.filename}
                  </option>
                ))}
              </select>
              <select
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
                style={{ padding: 8, borderRadius: 6, background: "#0f172a", color: "#fff", border: "1px solid #334155" }}
              >
                <option value={3}>Top 3</option>
                <option value={5}>Top 5</option>
              </select>
              <button
                type="submit"
                disabled={loading}
                style={{ padding: "8px 18px", background: "#10b981", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
              >
                {loading ? "Searching..." : "Search"}
              </button>
            </div>
          </form>

          {result && (
            <div style={{ marginTop: 20 }}>
              <h4>Grounded Answer</h4>
              <pre style={{ whiteSpace: "pre-wrap", background: "#0f172a", padding: 12, borderRadius: 6, fontSize: 13 }}>
                {result.answer}
              </pre>
              <h4>Ranked Citations ({result.retrieval_mode})</h4>
              {result.citations.map((c) => (
                <div key={c.chunk_id} style={{ background: "#0f172a", padding: 12, borderRadius: 6, marginBottom: 10, fontSize: 13 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", color: "#38bdf8", marginBottom: 6 }}>
                    <strong>{c.filename} — Page {c.page_number}</strong>
                    <span>RRF: {c.rrf_score} | Vec: {c.vector_similarity} | KW: {c.keyword_score}</span>
                  </div>
                  <div style={{ color: "#cbd5e1" }}>{c.content}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}