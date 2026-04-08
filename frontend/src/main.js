const API = "http://localhost:8000";
let token = localStorage.getItem("auth_token") || null;

/* ── Auth overlay ─────────────────────────────────────────────── */

function showAuthOverlay(expired = false) {
  document.getElementById("authOverlay").style.display = "flex";
  document.getElementById("userBadge").style.display   = "none";
  const banner = document.getElementById("sessionExpiredBanner");
  if (banner) banner.style.display = expired ? "flex" : "none";
}

function hideAuthOverlay(email) {
  document.getElementById("authOverlay").style.display = "none";
  const badge = document.getElementById("userBadge");
  badge.style.display = "flex";
  const stored = email || localStorage.getItem("auth_email") || "";
  document.getElementById("userEmail").textContent =
    stored || "";
  document.getElementById("userInitials").textContent =
    stored ? stored[0].toUpperCase() : "U";
}

window.logout = function () {
  token = null;
  localStorage.removeItem("auth_token");
  localStorage.removeItem("auth_email");
  showAuthOverlay(false);
};

window.authSwitchTab = function (tab) {
  document.getElementById("authPaneLogin").style.display    = tab === "login"    ? "" : "none";
  document.getElementById("authPaneRegister").style.display = tab === "register" ? "" : "none";
  document.getElementById("authTabLogin").classList.toggle("active",    tab === "login");
  document.getElementById("authTabRegister").classList.toggle("active", tab === "register");
};

async function authFetch(url, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (token) headers["Authorization"] = "Bearer " + token;
  let res;
  try {
    res = await fetch(url, { ...opts, headers });
  } catch {
    throw new Error("Network error – is the backend running?");
  }
  if (res.status === 401) {
    token = null;
    localStorage.removeItem("auth_token");
    showAuthOverlay(true);   // "session expired"
  }
  return res;
}

/* ── Shared state ────────────────────────────────────────────── */

let activeConvId = null;
let activeDocId  = null;

/* ── Utilities ───────────────────────────────────────────────── */

function setStatus(el, type, msg) { el.className = "status " + type; el.textContent = msg; }

function fmt(s) {
  return new Date(s).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" });
}

function fmtBytes(b) {
  if (b < 1024)        return b + " B";
  if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KB";
  return (b / 1024 / 1024).toFixed(2) + " MB";
}

function fileIconSvg(name) {
  const ext = (name || "").split(".").pop().toLowerCase();
  if (ext === "pdf")
    return '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="9" y1="15" x2="15" y2="15"/></svg>';
  return '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>';
}

function apiError(data, fallback) {
  if (!data) return fallback;
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail) && data.detail.length)
    return data.detail.map((e) => e.msg || JSON.stringify(e)).join("; ");
  return fallback;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/* ── Tabs ────────────────────────────────────────────────────── */

window.switchTab = function (tab) {
  document.getElementById("paneText").style.display = tab === "text" ? "" : "none";
  document.getElementById("paneFile").style.display = tab === "file" ? "" : "none";
  document.getElementById("tabText").classList.toggle("active", tab === "text");
  document.getElementById("tabFile").classList.toggle("active", tab === "file");
};

/* ── Drop zone ───────────────────────────────────────────────── */

const dropZone  = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    updateDropZone(e.dataTransfer.files[0].name);
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) updateDropZone(fileInput.files[0].name);
});

function updateDropZone(name) {
  dropZone.classList.add("has-file");
  dropZone.querySelector(".drop-zone-label").innerHTML =
    "&#10003; <strong>" + escHtml(name) + "</strong>";
  dropZone.querySelector(".drop-zone-icon").innerHTML = fileIconSvg(name);
}

/* ── Document library ────────────────────────────────────────── */

window.loadDocuments = async function () {
  const list = document.getElementById("docList");
  try {
    const res  = await authFetch(API + "/v1/documents");
    if (!res.ok) { list.innerHTML = '<div class="empty" style="color:var(--error-text)">Failed to load documents.</div>'; return; }
    const docs = await res.json();
    if (!docs.length) {
      list.innerHTML =
        '<div class="empty"><div class="ei"><svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg></div>No documents yet.</div>';
      return;
    }
    list.innerHTML = "";
    docs.forEach((d) => {
      const item = document.createElement("div");
      item.className = "doc-item" + (d.id === activeDocId ? " active" : "");
      item.dataset.id = d.id;
      item.innerHTML =
        '<div class="doc-icon">' + fileIconSvg(d.source_name) + "</div>" +
        '<div class="doc-info">' +
          '<div class="doc-name" title="' + escHtml(d.source_name) + '">' + escHtml(d.source_name) + "</div>" +
          '<div class="doc-meta">' + d.chunk_count + " chunks &middot; " + fmtBytes(d.size_bytes) + " &middot; " + fmt(d.created_at) + "</div>" +
        "</div>" +
        '<span class="doc-badge">' + d.chunk_count + " ch</span>" +
        '<button class="btn btn-danger" title="Delete" data-doc-id="' + d.id + '">&times;</button>';
      item.querySelector(".btn-danger").addEventListener("click", (e) => {
        e.stopPropagation();
        window.deleteDoc(d.id, e.currentTarget);
      });
      item.addEventListener("click", (e) => {
        if (e.target.closest(".btn-danger")) return;
        window.selectDocument(d.id, d.source_name);
      });
      list.appendChild(item);
    });
  } catch (e) {
    list.innerHTML = '<div class="empty" style="color:var(--error-text)">' + escHtml(e.message || "Failed to load documents.") + "</div>";
  }
};

window.selectDocument = function (id, name) {
  if (activeDocId === id) { window.clearDocFilter(); return; }
  activeDocId = id;
  document.querySelectorAll(".doc-item").forEach((el) =>
    el.classList.toggle("active", parseInt(el.dataset.id) === id)
  );
  document.getElementById("docFilterBadge").style.display = "flex";
  document.getElementById("docFilterName").textContent    = name;
  document.getElementById("question").placeholder = "Ask about \u201c" + name + "\u201d\u2026";
};

window.clearDocFilter = function () {
  activeDocId = null;
  document.querySelectorAll(".doc-item").forEach((el) => el.classList.remove("active"));
  document.getElementById("docFilterBadge").style.display = "none";
  document.getElementById("question").placeholder = "Ask something about your documents...";
};

window.deleteDoc = async function (id, btn) {
  if (!confirm("Delete this document and all its chunks?")) return;
  btn.disabled = true;
  const res = await authFetch(API + "/v1/documents/" + id, { method: "DELETE" });
  if (res.ok || res.status === 204) window.loadDocuments();
  else { btn.disabled = false; alert("Delete failed."); }
};

/* ── Ingest ──────────────────────────────────────────────────── */

document.getElementById("ingestBtn").addEventListener("click", async () => {
  const btn      = document.getElementById("ingestBtn");
  const statusEl = document.getElementById("ingestStatus");
  const isFile   = document.getElementById("tabFile").classList.contains("active");

  btn.disabled  = true;
  btn.innerHTML = '<div class="spinner"></div> Processing...';
  setStatus(statusEl, "info", "Chunking & embedding...");

  try {
    let res;
    if (isFile) {
      if (!fileInput.files.length) {
        setStatus(statusEl, "error", "Please select a file.");
        return;
      }
      const form = new FormData();
      form.append("file", fileInput.files[0]);
      const n = document.getElementById("fileSourceName").value.trim();
      if (n) form.append("source_name", n);
      res = await authFetch(API + "/v1/ingest/file", { method: "POST", body: form });
    } else {
      const name    = document.getElementById("sourceName").value.trim();
      const content = document.getElementById("docContent").value.trim();
      if (!name)    { setStatus(statusEl, "error", "Document name is required."); return; }
      if (!content) { setStatus(statusEl, "error", "Content cannot be empty.");   return; }
      res = await authFetch(API + "/v1/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_name: name, content }),
      });
    }
    const data = await res.json();
    if (!res.ok) throw new Error(apiError(data, "HTTP " + res.status));
    setStatus(statusEl, "ok", "Ingested successfully – " + data.chunk_count + " chunks created");
    window.loadDocuments();
  } catch (err) {
    setStatus(statusEl, "error", "Error: " + err.message);
  } finally {
    btn.disabled  = false;
    btn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 5v14M5 12l7 7 7-7"/></svg> Ingest';
  }
});

/* ── Conversations ───────────────────────────────────────────── */

window.loadConversations = async function () {
  const list = document.getElementById("convList");
  try {
    const res   = await authFetch(API + "/v1/conversations/");
    if (!res.ok) { list.innerHTML = '<div class="empty" style="color:var(--error-text)">Failed to load.</div>'; return; }
    const convs = await res.json();
    if (!convs.length) {
      list.innerHTML =
        '<div class="empty"><div class="ei"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/></svg></div>No conversations yet.</div>';
      return;
    }
    list.innerHTML = "";
    convs.forEach((c) => {
      const item  = document.createElement("div");
      item.className = "conv-item" + (c.id === activeConvId ? " active" : "");
      item.dataset.id = c.id;
      const title = c.title || "Conversation #" + c.id;
      item.innerHTML =
        '<div class="conv-dot"></div>' +
        '<div class="conv-info">' +
          '<div class="conv-title">' + escHtml(title) + "</div>" +
          '<div class="conv-meta">' + c.message_count + " msg &middot; " + fmt(c.updated_at) + "</div>" +
        "</div>" +
        '<button class="btn btn-danger" title="Delete" data-conv-id="' + c.id + '">&times;</button>';
      item.querySelector(".btn-danger").addEventListener("click", (e) => {
        e.stopPropagation();
        window.deleteConv(c.id);
      });
      item.addEventListener("click", (e) => {
        if (e.target.closest(".btn-danger")) return;
        window.selectConversation(c.id, title);
      });
      list.appendChild(item);
    });
  } catch (e) {
    list.innerHTML = '<div class="empty" style="color:var(--error-text)">Failed to load.</div>';
  }
};

window.newConversation = async function () {
  const title = prompt("Conversation title (optional):") || null;
  try {
    const res  = await authFetch(API + "/v1/conversations/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });
    const data = await res.json();
    if (res.ok) {
      await window.loadConversations();
      window.selectConversation(data.id, data.title || "Conversation #" + data.id);
    }
  } catch (e) { /* ignore */ }
};

window.deleteConv = async function (id) {
  if (!confirm("Delete this conversation?")) return;
  await authFetch(API + "/v1/conversations/" + id, { method: "DELETE" });
  if (activeConvId === id) {
    activeConvId = null;
    document.getElementById("chatHistory").innerHTML =
      '<div class="empty" id="chatEmpty"><div class="ei"><svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.3"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></div>Select or create a conversation, then ask a question about your documents.</div>';
    document.getElementById("chatTitle").textContent        = "Ask a Question";
    document.getElementById("convBadge").style.display      = "none";
    document.getElementById("citationsWrap").style.display  = "none";
  }
  window.loadConversations();
};

window.selectConversation = async function (id, title) {
  activeConvId = id;
  document.getElementById("chatTitle").textContent       = title;
  document.getElementById("convBadge").style.display     = "";
  document.querySelectorAll(".conv-item").forEach((el) =>
    el.classList.toggle("active", parseInt(el.dataset.id) === id)
  );
  try {
    const res  = await authFetch(API + "/v1/conversations/" + id + "/messages");
    const msgs = await res.json();
    const hist = document.getElementById("chatHistory");
    hist.innerHTML = "";
    if (!msgs.length) {
      hist.innerHTML = '<div class="empty">No messages yet. Ask your first question!</div>';
    } else {
      msgs.forEach((m) => appendMessage(m.role, m.content, false));
      hist.scrollTop = hist.scrollHeight;
    }
  } catch { /* ignore */ }
  document.getElementById("citationsWrap").style.display = "none";
  document.getElementById("traceBar").textContent        = "";
};

/* ── Chat helpers ────────────────────────────────────────────── */

function appendMessage(role, content, withCursor) {
  const hist  = document.getElementById("chatHistory");
  const empty = hist.querySelector(".empty");
  if (empty) empty.remove();
  const msg   = document.createElement("div");
  msg.className = "msg " + role;
  const label = role === "user" ? "You" : "Assistant";
  const init  = role === "user"
    ? ((localStorage.getItem("auth_email") || "U")[0].toUpperCase())
    : "AI";
  msg.innerHTML =
    '<div class="msg-header"><div class="msg-avatar">' + init + "</div><span>" + label + "</span></div>" +
    '<div class="bubble' + (withCursor ? " cursor" : "") + '">' + escHtml(content) + "</div>";
  hist.appendChild(msg);
  hist.scrollTop = hist.scrollHeight;
  return msg.querySelector(".bubble");
}

function renderCitations(citations) {
  const wrap = document.getElementById("citationsWrap");
  if (!citations.length) { wrap.style.display = "none"; return; }
  wrap.style.display = "flex";
  wrap.innerHTML =
    '<div class="citations-label">' +
    '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>' +
    "Sources (" + citations.length + ")</div>";
  citations.forEach((c, i) => {
    const div = document.createElement("div");
    div.className = "citation";
    div.innerHTML =
      '<div class="meta">[' + (i + 1) + "] " + escHtml(c.source_name) +
      " <span>chunk " + c.chunk_index + "</span>" +
      '<span class="sim-badge">' + (c.similarity * 100).toFixed(0) + "%</span></div>" +
      '<div class="text">' + escHtml(c.chunk_text) + "</div>";
    wrap.appendChild(div);
  });
}

/* ── Ask / QA ────────────────────────────────────────────────── */

window.ask = async function () {
  const btn      = document.getElementById("askBtn");
  const statusEl = document.getElementById("qaStatus");
  const qInput   = document.getElementById("question");
  const question = qInput.value.trim();
  if (!question)     { setStatus(statusEl, "error", "Please enter a question."); return; }
  if (!activeConvId) { setStatus(statusEl, "error", "Select or create a conversation first."); return; }

  btn.disabled  = true;
  btn.innerHTML = '<div class="spinner"></div>';
  qInput.value  = "";
  setStatus(statusEl, "info", "Thinking...");
  document.getElementById("citationsWrap").style.display = "none";
  document.getElementById("traceBar").textContent        = "";
  appendMessage("user", question);

  try {
    const res = await authFetch(API + "/v1/qa/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        conversation_id: activeConvId,
        ...(activeDocId ? { document_id: activeDocId } : {}),
      }),
    });
    if (!res.ok) {
      const e = await res.json().catch(() => ({}));
      throw new Error(apiError(e, "HTTP " + res.status));
    }
    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", bubble = null, fullText = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6);
        if (payload === "[DONE]") break;
        let evt;
        try { evt = JSON.parse(payload); } catch { continue; }
        if (evt.type === "meta") {
          renderCitations(evt.citations || []);
          if (evt.trace_id)
            document.getElementById("traceBar").textContent = "trace: " + evt.trace_id;
        } else if (evt.type === "token") {
          if (!bubble) { bubble = appendMessage("assistant", "", true); fullText = ""; }
          fullText += evt.content;
          bubble.textContent = fullText;
          bubble.classList.add("cursor");
          document.getElementById("chatHistory").scrollTop =
            document.getElementById("chatHistory").scrollHeight;
        } else if (evt.type === "error") {
          setStatus(statusEl, "error", "Error: " + evt.detail);
        }
      }
    }
    if (bubble) bubble.classList.remove("cursor");
    window.loadConversations();
    setStatus(statusEl, "ok", "Done.");
  } catch (err) {
    setStatus(statusEl, "error", "Error: " + err.message);
  } finally {
    btn.disabled  = false;
    btn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg> Ask';
  }
};

document.getElementById("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) window.ask();
});

/* ── Auth form handlers ──────────────────────────────────────── */

document.getElementById("loginBtn").addEventListener("click", async () => {
  const email    = document.getElementById("loginEmail").value.trim();
  const password = document.getElementById("loginPassword").value;
  const statusEl = document.getElementById("loginStatus");
  if (!email || !password) { setStatus(statusEl, "error", "Email and password required."); return; }

  const res  = await fetch(API + "/v1/auth/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ username: email, password }).toString(),
  });
  const data = await res.json();
  if (!res.ok) { setStatus(statusEl, "error", apiError(data, "Login failed.")); return; }

  token = data.access_token;
  localStorage.setItem("auth_token", token);
  localStorage.setItem("auth_email", email);
  hideAuthOverlay(email);
  window.loadDocuments();
  window.loadConversations();
});

document.getElementById("registerBtn").addEventListener("click", async () => {
  const email    = document.getElementById("registerEmail").value.trim();
  const password = document.getElementById("registerPassword").value;
  const statusEl = document.getElementById("registerStatus");
  if (!email || !password) { setStatus(statusEl, "error", "Email and password required."); return; }

  const res  = await fetch(API + "/v1/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json();
  if (!res.ok) { setStatus(statusEl, "error", apiError(data, "Registration failed.")); return; }

  setStatus(statusEl, "ok", "Account created! Signing in...");
  const lr  = await fetch(API + "/v1/auth/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ username: email, password }).toString(),
  });
  const ld = await lr.json();
  if (lr.ok) {
    token = ld.access_token;
    localStorage.setItem("auth_token", token);
    localStorage.setItem("auth_email", email);
    hideAuthOverlay(email);
    window.loadDocuments();
    window.loadConversations();
  }
});

["loginPassword", "loginEmail"].forEach((id) =>
  document.getElementById(id).addEventListener("keydown", (e) => {
    if (e.key === "Enter") document.getElementById("loginBtn").click();
  })
);

/* ── Boot ────────────────────────────────────────────────────── */

if (token) {
  hideAuthOverlay(localStorage.getItem("auth_email") || "");
  window.loadDocuments();
  window.loadConversations();
} else {
  showAuthOverlay(false);
}
