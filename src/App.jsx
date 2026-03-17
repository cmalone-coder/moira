import { useState, useRef, useEffect } from "react";

const ANTHROPIC_API = "https://api.anthropic.com/v1/messages";
const CRAWL_API = "/api/crawl"; // Vercel serverless function
const API_KEY = import.meta.env.VITE_ANTHROPIC_API_KEY;
const CHUNK_SIZE = 400;
const CHUNK_OVERLAP = 50;
const TOP_K = 6;

// ─── RAG: chunking + TF-IDF retrieval ────────────────────────────────────────

function tokenize(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
}

function chunkText(text) {
  const words = text.split(/\s+/).filter(Boolean);
  const chunks = [];
  let i = 0;
  while (i < words.length) {
    const slice = words.slice(i, i + CHUNK_SIZE).join(" ");
    if (slice.trim()) chunks.push(slice);
    i += CHUNK_SIZE - CHUNK_OVERLAP;
  }
  return chunks;
}

function buildTFIDF(chunks) {
  const tokenizedChunks = chunks.map(tokenize);
  const N = chunks.length;
  const df = {};
  tokenizedChunks.forEach(tokens => {
    [...new Set(tokens)].forEach(t => { df[t] = (df[t] || 0) + 1; });
  });
  return tokenizedChunks.map((tokens, idx) => {
    const tf = {};
    tokens.forEach(t => { tf[t] = (tf[t] || 0) + 1; });
    const vec = {};
    Object.keys(tf).forEach(t => {
      vec[t] = (tf[t] / tokens.length) * Math.log((N + 1) / (df[t] + 1));
    });
    return { vec, text: chunks[idx] };
  });
}

function cosineSim(vecA, vecB) {
  const keys = new Set([...Object.keys(vecA), ...Object.keys(vecB)]);
  let dot = 0, magA = 0, magB = 0;
  keys.forEach(k => {
    const a = vecA[k] || 0, b = vecB[k] || 0;
    dot += a * b; magA += a * a; magB += b * b;
  });
  return magA && magB ? dot / (Math.sqrt(magA) * Math.sqrt(magB)) : 0;
}

function retrieveTopK(queryVec, index, k) {
  return index
    .map((entry, i) => ({ score: cosineSim(queryVec, entry.vec), i }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k)
    .sort((a, b) => a.i - b.i)
    .map(({ i }) => index[i].text);
}

// ─── Text rendering: hyperlinks + word-wrap ───────────────────────────────────

const URL_REGEX = /(https?:\/\/[^\s<>"']+)/g;

function renderWithLinks(text) {
  const parts = text.split(URL_REGEX);
  URL_REGEX.lastIndex = 0;
  return parts.map((part, i) => {
    if (/^https?:\/\//.test(part)) {
      return (
        <a key={i} href={part} target="_blank" rel="noopener noreferrer" className="chat-link">
          {part}
        </a>
      );
    }
    return part;
  });
}

function MessageContent({ text }) {
  const lines = text.split("\n");
  return (
    <span className="msg-text">
      {lines.map((line, i) => (
        <span key={i}>
          {renderWithLinks(line)}
          {i < lines.length - 1 && <br />}
        </span>
      ))}
    </span>
  );
}

function countWords(text) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

// ─── Styles ───────────────────────────────────────────────────────────────────

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'IBM Plex Sans', sans-serif; background: #0d0f12; color: #e2e8f0; height: 100vh; overflow: hidden; }
  .app { display: flex; height: 100vh; background: #0d0f12; }

  .sidebar { width: 300px; min-width: 300px; background: #111318; border-right: 1px solid #1e2330; display: flex; flex-direction: column; overflow: hidden; }
  .sidebar-header { padding: 24px 20px 16px; border-bottom: 1px solid #1e2330; }
  .brand { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
  .brand-icon { width: 28px; height: 28px; background: linear-gradient(135deg, #3b82f6, #06b6d4); border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 14px; }
  .brand-name { font-family: 'IBM Plex Mono', monospace; font-size: 14px; font-weight: 500; color: #f1f5f9; letter-spacing: 0.05em; }
  .brand-sub { font-size: 11px; color: #475569; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.08em; text-transform: uppercase; margin-left: 38px; }

  .sidebar-section { padding: 16px 20px; flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
  .section-label { font-family: 'IBM Plex Mono', monospace; font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em; color: #334155; margin-bottom: 2px; }

  /* Sync from website */
  .sync-box { background: #0a0d12; border: 1px solid #1e2330; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
  .sync-url-row { display: flex; gap: 6px; }
  .sync-input {
    flex: 1; background: #0d1520; border: 1px solid #1e3a5f; border-radius: 6px;
    color: #93c5fd; font-family: 'IBM Plex Mono', monospace; font-size: 10px;
    padding: 7px 10px; outline: none; transition: border-color 0.2s;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .sync-input:focus { border-color: #3b82f6; }
  .sync-input::placeholder { color: #1e3a5f; }
  .sync-btn {
    padding: 7px 12px; background: linear-gradient(135deg, #1d4ed8, #0e7490);
    border: none; border-radius: 6px; color: white; font-size: 11px;
    font-family: 'IBM Plex Mono', monospace; cursor: pointer; white-space: nowrap;
    transition: all 0.2s; flex-shrink: 0;
  }
  .sync-btn:hover { opacity: 0.85; transform: translateY(-1px); }
  .sync-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

  .sync-status { font-size: 11px; font-family: 'IBM Plex Mono', monospace; display: flex; align-items: center; gap: 6px; }
  .sync-status.syncing { color: #60a5fa; }
  .sync-status.success { color: #4ade80; }
  .sync-status.error { color: #f87171; }

  .crawl-pages { display: flex; flex-direction: column; gap: 3px; max-height: 120px; overflow-y: auto; }
  .crawl-page { font-size: 10px; font-family: 'IBM Plex Mono', monospace; color: #475569; padding: 2px 0; border-bottom: 1px solid #1a2030; display: flex; align-items: center; gap: 5px; }
  .crawl-page:last-child { border-bottom: none; }
  .crawl-page-dot { width: 4px; height: 4px; border-radius: 50%; background: #4ade80; flex-shrink: 0; }

  /* Manual KB */
  .kb-upload-area { border: 1.5px dashed #1e2d45; border-radius: 8px; padding: 14px; text-align: center; cursor: pointer; transition: all 0.2s; background: #0d1520; position: relative; }
  .kb-upload-area:hover, .kb-upload-area.drag-over { border-color: #3b82f6; background: #0f1e35; }
  .kb-upload-area input[type="file"] { position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%; }
  .upload-icon { font-size: 18px; margin-bottom: 4px; }
  .upload-text { font-size: 11px; color: #64748b; line-height: 1.5; }
  .upload-text strong { color: #3b82f6; display: block; }

  .kb-textarea { width: 100%; background: #0a0d12; border: 1px solid #1e2330; border-radius: 8px; color: #cbd5e1; font-family: 'IBM Plex Mono', monospace; font-size: 11px; line-height: 1.6; padding: 12px; resize: vertical; min-height: 100px; max-height: 180px; outline: none; transition: border-color 0.2s; }
  .kb-textarea:focus { border-color: #3b82f6; }
  .kb-textarea::placeholder { color: #2d3748; }

  .divider { border: none; border-top: 1px solid #1a2030; margin: 2px 0; }

  .kb-stats { display: flex; gap: 8px; }
  .kb-stat { flex: 1; background: #0a0d12; border: 1px solid #1a2030; border-radius: 6px; padding: 8px 10px; text-align: center; }
  .kb-stat-value { font-family: 'IBM Plex Mono', monospace; font-size: 16px; font-weight: 500; color: #3b82f6; }
  .kb-stat-label { font-size: 10px; color: #475569; margin-top: 2px; }

  .rag-badge { display: flex; align-items: center; gap: 6px; padding: 8px 12px; border-radius: 6px; background: #0a1a10; border: 1px solid #14532d; font-size: 11px; color: #4ade80; font-family: 'IBM Plex Mono', monospace; }
  .rag-dot { width: 6px; height: 6px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 6px #4ade80; animation: pulse 2s infinite; }
  .indexing-badge { display: flex; align-items: center; gap: 6px; padding: 8px 12px; border-radius: 6px; background: #0a1020; border: 1px solid #1e3a5f; font-size: 11px; color: #60a5fa; font-family: 'IBM Plex Mono', monospace; }

  .clear-btn { width: 100%; padding: 8px; background: transparent; border: 1px solid #1e2330; border-radius: 6px; color: #475569; font-size: 12px; cursor: pointer; font-family: 'IBM Plex Sans', sans-serif; transition: all 0.2s; }
  .clear-btn:hover { border-color: #ef4444; color: #ef4444; background: #1a0808; }

  /* Main chat */
  .main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
  .chat-header { padding: 18px 28px; border-bottom: 1px solid #1e2330; display: flex; align-items: center; justify-content: space-between; background: #0d0f12; }
  .chat-title { font-size: 15px; font-weight: 500; color: #f1f5f9; }
  .chat-subtitle { font-size: 12px; color: #475569; margin-top: 2px; font-family: 'IBM Plex Mono', monospace; }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; box-shadow: 0 0 6px #10b981; animation: pulse 2s infinite; }
  .status-dot.inactive { background: #334155; box-shadow: none; animation: none; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }

  .messages { flex: 1; overflow-y: auto; padding: 24px 28px; display: flex; flex-direction: column; gap: 20px; scroll-behavior: smooth; }
  .messages::-webkit-scrollbar { width: 4px; }
  .messages::-webkit-scrollbar-track { background: transparent; }
  .messages::-webkit-scrollbar-thumb { background: #1e2330; border-radius: 2px; }

  .empty-state { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px; color: #334155; text-align: center; padding: 40px; }
  .empty-icon { font-size: 36px; opacity: 0.4; }
  .empty-title { font-size: 16px; color: #475569; font-weight: 500; }
  .empty-text { font-size: 13px; color: #334155; line-height: 1.6; max-width: 340px; }

  .message { display: flex; gap: 12px; animation: fadeUp 0.3s ease; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  .message.user { flex-direction: row-reverse; }
  .avatar { width: 30px; height: 30px; border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 13px; flex-shrink: 0; margin-top: 2px; }
  .avatar.user { background: #1e3a5f; color: #60a5fa; }
  .avatar.bot { background: linear-gradient(135deg, #1a2f4a, #0f2d4a); color: #38bdf8; border: 1px solid #1e3a5f; }

  .bubble { max-width: 68%; padding: 12px 16px; border-radius: 10px; font-size: 14px; line-height: 1.65; overflow-wrap: break-word; word-break: break-word; min-width: 0; }
  .message.user .bubble { background: #1a2a45; border: 1px solid #1e3a5f; color: #bfdbfe; border-radius: 10px 2px 10px 10px; }
  .message.bot .bubble { background: #111318; border: 1px solid #1e2330; color: #cbd5e1; border-radius: 2px 10px 10px 10px; }
  .message.bot .bubble.error { border-color: #4a1515; background: #180a0a; color: #fca5a5; }

  .chat-link { color: #38bdf8; text-decoration: underline; text-decoration-color: #1e4a6a; text-underline-offset: 2px; word-break: break-all; transition: color 0.15s; }
  .chat-link:hover { color: #7dd3fc; text-decoration-color: #38bdf8; }
  .msg-text { display: inline; white-space: pre-wrap; overflow-wrap: break-word; word-break: break-word; }

  .retrieved-badge { font-size: 10px; color: #334155; margin-top: 8px; font-family: 'IBM Plex Mono', monospace; border-top: 1px solid #1a2030; padding-top: 6px; }

  .typing-indicator { display: flex; gap: 4px; align-items: center; padding: 4px 2px; }
  .typing-dot { width: 6px; height: 6px; background: #3b82f6; border-radius: 50%; animation: bounce 1.2s infinite; }
  .typing-dot:nth-child(2) { animation-delay: 0.2s; }
  .typing-dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%, 60%, 100% { transform: translateY(0); opacity: 0.4; } 30% { transform: translateY(-5px); opacity: 1; } }

  .input-area { padding: 16px 28px 20px; border-top: 1px solid #1e2330; background: #0d0f12; }
  .no-kb-warning { display: flex; align-items: center; gap: 8px; padding: 10px 14px; background: #1a1400; border: 1px solid #3d2f00; border-radius: 8px; margin-bottom: 10px; font-size: 12px; color: #fbbf24; }
  .input-row { display: flex; gap: 10px; align-items: flex-end; }
  .input-box { flex: 1; background: #111318; border: 1px solid #1e2330; border-radius: 10px; color: #e2e8f0; font-family: 'IBM Plex Sans', sans-serif; font-size: 14px; padding: 12px 16px; resize: none; outline: none; max-height: 120px; min-height: 46px; line-height: 1.5; transition: border-color 0.2s; }
  .input-box:focus { border-color: #3b82f6; }
  .input-box::placeholder { color: #2d3748; }
  .send-btn { width: 46px; height: 46px; background: linear-gradient(135deg, #3b82f6, #06b6d4); border: none; border-radius: 10px; cursor: pointer; display: flex; align-items: center; justify-content: center; color: white; font-size: 18px; transition: all 0.2s; flex-shrink: 0; }
  .send-btn:hover { transform: translateY(-1px); box-shadow: 0 4px 16px rgba(59,130,246,0.4); }
  .send-btn:disabled { opacity: 0.35; cursor: not-allowed; transform: none; box-shadow: none; }
  .input-hint { font-size: 11px; color: #2d3748; margin-top: 8px; font-family: 'IBM Plex Mono', monospace; }

  /* spinning loader */
  @keyframes spin { to { transform: rotate(360deg); } }
  .spin { display: inline-block; animation: spin 1s linear infinite; }
`;

// ─── Main Component ───────────────────────────────────────────────────────────

const DEFAULT_SITE_URL = "https://sites.google.com/profitexpansiongroup.com/gl-101/home";

export default function KnowledgebaseChat() {
  const [knowledgebase, setKnowledgebase] = useState("");
  const [ragIndex, setRagIndex] = useState(null);
  const [indexing, setIndexing] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  // Sync state
  const [siteUrl, setSiteUrl] = useState(DEFAULT_SITE_URL);
  const [syncing, setSyncing] = useState(false);
  const [syncStatus, setSyncStatus] = useState(null); // null | { type, message, pages }

  const messagesEndRef = useRef(null);
  const indexTimerRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

useEffect(() => {
  const timer = setTimeout(() => {
    handleSync();
  }, 1000);
  return () => clearTimeout(timer);
}, []);

  // Debounced RAG index build
  useEffect(() => {
    if (!knowledgebase.trim()) { setRagIndex(null); return; }
    setIndexing(true);
    clearTimeout(indexTimerRef.current);
    indexTimerRef.current = setTimeout(() => {
      const chunks = chunkText(knowledgebase);
      const index = buildTFIDF(chunks);
      setRagIndex(index);
      setIndexing(false);
    }, 600);
    return () => clearTimeout(indexTimerRef.current);
  }, [knowledgebase]);

  // ── Google Sites crawler sync ──────────────────────────────────────────────

  const handleSync = async () => {
    if (!siteUrl.trim() || syncing) return;
    setSyncing(true);
    setSyncStatus({ type: "syncing", message: "Crawling site pages..." });

    try {
      const encodedUrl = encodeURIComponent(siteUrl.trim());
      const res = await fetch(`${CRAWL_API}?url=${encodedUrl}`);
      const data = await res.json();

      if (!res.ok || !data.success) {
        throw new Error(data.error || "Crawl failed");
      }

      setKnowledgebase(data.knowledgebase);
      setSyncStatus({
        type: "success",
        message: `✓ Synced ${data.pageCount} pages`,
        pages: data.pages
      });
    } catch (err) {
      setSyncStatus({ type: "error", message: `✗ ${err.message}` });
    } finally {
      setSyncing(false);
    }
  };

  // ── File upload ────────────────────────────────────────────────────────────

  const handleFileUpload = async (file) => {
    if (!file) return;
    if (file.type === "text/plain" || file.name.endsWith(".txt") || file.name.endsWith(".md")) {
      const text = await file.text();
      setKnowledgebase(prev => prev ? prev + "\n\n---\n\n" + text : text);
    } else {
      alert("Please upload a .txt or .md file.");
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    handleFileUpload(e.dataTransfer.files[0]);
  };

  // ── Chat ───────────────────────────────────────────────────────────────────

  const sendMessage = async () => {
    if (!input.trim() || loading) return;

    const userMsg = { role: "user", content: input.trim() };
    setMessages(prev => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    let contextChunks = [];
    let systemPrompt;

    if (ragIndex && ragIndex.length > 0) {
      const queryTokens = tokenize(userMsg.content);
      const tf = {};
      queryTokens.forEach(t => { tf[t] = (tf[t] || 0) + 1; });
      const queryVec = {};
      Object.keys(tf).forEach(t => { queryVec[t] = tf[t] / queryTokens.length; });
      contextChunks = retrieveTopK(queryVec, ragIndex, TOP_K);

      systemPrompt = `You are a knowledgeable internal assistant for a customer service team. Answer questions using ONLY the relevant excerpts below from the internal knowledgebase. If the answer isn't present, say so clearly.

RELEVANT EXCERPTS (top ${TOP_K} chunks retrieved from the knowledgebase):
---
${contextChunks.join("\n\n---\n\n")}
---

Instructions:
- Answer only from the excerpts above
- If not covered: "I don't see that in the knowledgebase."
- Be concise and practical
- Include URLs exactly as they appear`;
    } else if (knowledgebase.trim()) {
      systemPrompt = `You are a helpful internal assistant. Answer using ONLY the content below.\n\nKNOWLEDGEBASE:\n---\n${knowledgebase.slice(0, 60000)}\n---`;
    } else {
      systemPrompt = `You are a helpful assistant. No knowledgebase is loaded. Tell the user to sync their Google Site or paste content in the sidebar.`;
    }

    try {
      const history = [...messages, userMsg].map(m => ({ role: m.role, content: m.content }));
      const res = await fetch(ANTHROPIC_API, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": API_KEY,
          "anthropic-version": "2023-06-01",
          "anthropic-dangerous-direct-browser-access": "true",
        },
        body: JSON.stringify({
          model: "claude-sonnet-4-5",
          max_tokens: 1000,
          system: systemPrompt,
          messages: history
        })
      });
      const data = await res.json();
      const reply = data.content?.[0]?.text || "No response received.";
      setMessages(prev => [...prev, { role: "assistant", content: reply, chunks: contextChunks.length }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: "assistant", content: "⚠️ Error connecting to the API.", error: true }]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  };

  const hasKB = knowledgebase.trim().length > 0;
  const wordCount = countWords(knowledgebase);
  const chunkCount = ragIndex?.length || 0;

  return (
    <>
      <style>{styles}</style>
      <div className="app">

        {/* ── SIDEBAR ── */}
        <div className="sidebar">
          <div className="sidebar-header">
            <div className="brand">
              <div className="brand-icon">🧠</div>
              <span className="brand-name">KnowledgeChat</span>
            </div>
            <div className="brand-sub">Internal Tool</div>
          </div>

          <div className="sidebar-section">

            {/* Google Sites Sync */}
            <div className="section-label">Sync from Google Site</div>
            <div className="sync-box">
              <div className="sync-url-row">
                <input
                  className="sync-input"
                  value={siteUrl}
                  onChange={e => setSiteUrl(e.target.value)}
                  placeholder="https://sites.google.com/..."
                  title={siteUrl}
                />
                <button className="sync-btn" onClick={handleSync} disabled={syncing || !siteUrl.trim()}>
                  {syncing ? <span className="spin">↻</span> : "Sync"}
                </button>
              </div>

              {syncStatus && (
                <div className={`sync-status ${syncStatus.type}`}>
                  {syncStatus.type === "syncing" && <span className="spin">↻</span>}
                  {syncStatus.message}
                </div>
              )}

              {syncStatus?.type === "success" && syncStatus.pages && (
                <div className="crawl-pages">
                  {syncStatus.pages.map((p, i) => (
                    <div key={i} className="crawl-page">
                      <div className="crawl-page-dot" />
                      {p.title}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <hr className="divider" />

            {/* Manual upload / paste */}
            <div className="section-label">Or load manually</div>

            <div
              className={`kb-upload-area ${dragOver ? "drag-over" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
            >
              <input type="file" accept=".txt,.md" onChange={(e) => handleFileUpload(e.target.files[0])} />
              <div className="upload-icon">📄</div>
              <div className="upload-text">
                <strong>Click or drop a file</strong>
                .txt or .md supported
              </div>
            </div>

            <textarea
              className="kb-textarea"
              value={knowledgebase}
              onChange={(e) => setKnowledgebase(e.target.value)}
              placeholder={"Or paste text directly...\n\nThis will be auto-populated when you sync your Google Site above."}
            />

            {/* Stats */}
            {hasKB && (
              <div className="kb-stats">
                <div className="kb-stat">
                  <div className="kb-stat-value">{wordCount.toLocaleString()}</div>
                  <div className="kb-stat-label">words</div>
                </div>
                <div className="kb-stat">
                  <div className="kb-stat-value">{chunkCount}</div>
                  <div className="kb-stat-label">chunks</div>
                </div>
                <div className="kb-stat">
                  <div className="kb-stat-value">{TOP_K}</div>
                  <div className="kb-stat-label">retrieved</div>
                </div>
              </div>
            )}

            {hasKB && !indexing && ragIndex && (
              <div className="rag-badge">
                <div className="rag-dot" />
                RAG index ready · {chunkCount} chunks
              </div>
            )}
            {hasKB && indexing && (
              <div className="indexing-badge"><span className="spin">↻</span> Indexing...</div>
            )}

            {hasKB && (
              <button className="clear-btn" onClick={() => {
                setKnowledgebase(""); setMessages([]); setRagIndex(null); setSyncStatus(null);
              }}>
                Clear knowledgebase & chat
              </button>
            )}
          </div>
        </div>

        {/* ── MAIN CHAT ── */}
        <div className="main">
          <div className="chat-header">
            <div>
              <div className="chat-title">Chat with your Knowledgebase</div>
              <div className="chat-subtitle">
                {hasKB
                  ? `${wordCount.toLocaleString()} words · ${chunkCount} chunks · Top-${TOP_K} RAG`
                  : "No knowledgebase loaded — sync your Google Site to get started"}
              </div>
            </div>
            <div className={`status-dot ${hasKB && ragIndex ? "" : "inactive"}`} />
          </div>

          <div className="messages">
            {messages.length === 0 && !loading && (
              <div className="empty-state">
                <div className="empty-icon">💬</div>
                <div className="empty-title">{hasKB ? "Ready" : "Sync your knowledgebase"}</div>
                <div className="empty-text">
                  {hasKB
                    ? `${chunkCount} chunks indexed from your Google Site. Ask anything.`
                    : 'Click "Sync" in the sidebar to pull in your Google Site content, then ask questions here.'}
                </div>
              </div>
            )}

            {messages.map((msg, i) => (
              <div key={i} className={`message ${msg.role === "user" ? "user" : "bot"}`}>
                <div className={`avatar ${msg.role === "user" ? "user" : "bot"}`}>
                  {msg.role === "user" ? "U" : "AI"}
                </div>
                <div className={`bubble ${msg.error ? "error" : ""}`}>
                  <MessageContent text={msg.content} />
                  {msg.chunks > 0 && (
                    <div className="retrieved-badge">↑ answered from {msg.chunks} retrieved chunks</div>
                  )}
                </div>
              </div>
            ))}

            {loading && (
              <div className="message bot">
                <div className="avatar bot">AI</div>
                <div className="bubble">
                  <div className="typing-indicator">
                    <div className="typing-dot" /><div className="typing-dot" /><div className="typing-dot" />
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <div className="input-area">
            {!hasKB && (
              <div className="no-kb-warning">
                ⚠️ Sync your Google Site in the sidebar to enable knowledgebase answers
              </div>
            )}
            <div className="input-row">
              <textarea
                className="input-box"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={hasKB ? "Ask a question about your knowledgebase..." : "Load a knowledgebase first..."}
                rows={1}
              />
              <button className="send-btn" onClick={sendMessage} disabled={loading || !input.trim()} title="Send (Enter)">↑</button>
            </div>
            <div className="input-hint">Enter to send · Shift+Enter for new line</div>
          </div>
        </div>

      </div>
    </>
  );
}
