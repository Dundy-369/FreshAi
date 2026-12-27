const CONTRACT = "agent-search/1";
let lastOpened = null;
let showRaw = false;

const el = (id) => document.getElementById(id);

function getApiBase() {
  const custom = el("apiBaseInput").value.trim().replace(/\/+$/, "");
  if (custom) return custom;
  if (window.location.protocol === "file:") return "http://127.0.0.1:8787";
  return "";
}

async function checkHealth() {
  const badge = el("healthBadge");
  try {
    const res = await fetch(`${getApiBase()}/health`);
    const data = await res.json();
    if (res.ok && data.status === "ok") {
      badge.className = "pill ok";
      badge.innerHTML = '<span class="dot"></span>Engine Online (/health ok)';
      return;
    }
  } catch (_) {}
  badge.className = "pill danger";
  badge.innerHTML = '<span class="dot"></span>Engine Unreachable';
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function warningClass(code) {
  if (code === "injection") return "danger";
  if (code === "outdated" || code === "login_required") return "warn";
  return "";
}

function renderWarnings(warnings, container) {
  if (!warnings || !warnings.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = warnings.map((w) => `
    <div class="warning-box ${escapeHtml(w.code)}">
      <span class="pill ${warningClass(w.code)}" style="margin-right:6px;">${escapeHtml(w.code)}</span>
      ${escapeHtml(w.detail)}
    </div>
  `).join("");
}

async function callApi(path, payload) {
  const t0 = performance.now();
  const res = await fetch(`${getApiBase()}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const text = await res.text();
  const ms = Math.round(performance.now() - t0);
  const bytes = new Blob([text]).size;
  const maxBytes = path === "/open" ? 262144 : 65536;
  const pct = Math.min(100, Math.round((bytes / maxBytes) * 100));

  let data;
  try {
    data = JSON.parse(text);
  } catch {
    data = { raw: text };
  }

  el("lastEndpoint").textContent = `${path} (${res.status}, ${ms} ms)`;
  el("byteBudgetText").textContent = `${(bytes / 1024).toFixed(1)} / ${maxBytes / 1024} KiB (${pct}%)`;
  el("byteMeterFill").style.width = `${Math.max(2, pct)}%`;
  el("jsonPre").textContent = JSON.stringify({ request: payload, response: data }, null, 2);

  if (!res.ok || data.error) {
    throw new Error(data?.error?.message || `HTTP ${res.status}`);
  }
  return { data, ms, bytes };
}

function getEffectiveRole() {
  const sel = el("roleInput").value.trim();
  if (sel === "custom") return el("customRoleInput").value.trim() || null;
  return sel || null;
}

async function runFind(e, autoAdvance = false) {
  if (e) e.preventDefault();
  const btn = el("findBtn");
  const autoBtn = el("autoRunBtn");
  const query = el("queryInput").value.trim();
  const role = getEffectiveRole();
  const ageVal = parseInt(el("freshnessInput").value, 10);
  const searchUrl = el("searchUrlInput").value.trim();

  const payload = {
    contract: CONTRACT,
    query,
    role,
    freshness: Number.isFinite(ageVal) && ageVal > 0 ? { max_age_days: ageVal } : null,
  };
  if (searchUrl) payload.source = { search_url: searchUrl };

  btn.disabled = true;
  autoBtn.disabled = true;
  el("findMeta").textContent = "Searching...";
  el("findBody").innerHTML = '<div class="empty">Querying search providers &amp; ranking sources...</div>';

  try {
    const { data, ms, bytes } = await callApi("/find", payload);
    el("findMeta").textContent = `${data.results.length} results · ${ms} ms · ${(bytes / 1024).toFixed(1)} KiB`;
    if (!data.results.length) {
      el("findBody").innerHTML = '<div class="empty">No matching results found.</div>';
      return;
    }

    el("findBody").innerHTML = "";
    data.results.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "item-card";
      card.innerHTML = `
        <div class="item-title">${idx + 1}. ${escapeHtml(item.title)}</div>
        <div class="item-url">${escapeHtml(item.url)}</div>
        <div class="item-why">${escapeHtml(item.why)}</div>
        <div class="badges">
          <span class="trust-bar">trust ${Number(item.trust).toFixed(2)}</span>
          <span class="pill">${item.date ? escapeHtml(item.date) : "undated"}</span>
        </div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll("#findBody .item-card").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
        el("directUrlInput").value = item.url;
        runInspect(item.url, false);
      });
      el("findBody").appendChild(card);
    });

    if (autoAdvance && data.results[0]) {
      const firstCard = el("findBody").querySelector(".item-card");
      if (firstCard) firstCard.classList.add("active");
      el("directUrlInput").value = data.results[0].url;
      await runInspect(data.results[0].url, true);
    }
  } catch (err) {
    el("findMeta").textContent = "Error";
    el("findBody").innerHTML = `<div class="warning-box injection">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    autoBtn.disabled = false;
  }
}

async function runInspect(url, autoOpenTop = false) {
  const query = el("queryInput").value.trim() || url;
  el("inspectMeta").textContent = "Inspecting...";
  el("inspectWarnings").innerHTML = "";
  el("inspectBody").innerHTML = '<div class="empty">Fetching &amp; slicing document...</div>';

  try {
    const { data, ms, bytes } = await callApi("/inspect", { contract: CONTRACT, url, query });
    el("inspectMeta").textContent = `${data.outline.length} slices · ${ms} ms · ${(bytes / 1024).toFixed(1)} KiB`;
    renderWarnings(data.warnings, el("inspectWarnings"));
    if (!data.outline.length) {
      el("inspectBody").innerHTML = '<div class="empty">Document produced no extractable slices.</div>';
      return;
    }

    el("inspectBody").innerHTML = "";
    data.outline.forEach((sl, idx) => {
      const card = document.createElement("div");
      card.className = "item-card";
      card.innerHTML = `
        <div class="item-title">${idx + 1}. ${escapeHtml(sl.title || sl.slice_id)}</div>
        <div class="badges" style="margin-top:4px;">
          <span class="pill info">${escapeHtml(sl.kind)}</span>
          <span class="pill">${escapeHtml(sl.slice_id)}</span>
          <span class="pill">~${sl.tokens} tok</span>
        </div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll("#inspectBody .item-card").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
        runOpen(url, sl.slice_id);
      });
      el("inspectBody").appendChild(card);
    });

    if (autoOpenTop && data.outline[0]) {
      const firstSlice = el("inspectBody").querySelector(".item-card");
      if (firstSlice) firstSlice.classList.add("active");
      await runOpen(url, data.outline[0].slice_id);
    }
  } catch (err) {
    el("inspectMeta").textContent = "Error";
    el("inspectBody").innerHTML = `<div class="warning-box injection">${escapeHtml(err.message)}</div>`;
  }
}

function renderFormattedContent(text) {
  const lines = text.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    if (lines[i].trim().startsWith("|") && i + 1 < lines.length && /^\|\s*---/.test(lines[i + 1].trim())) {
      const tableLines = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i].trim());
        i++;
      }
      const parseRow = (row) => row.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const headers = parseRow(tableLines[0]);
      const rows = tableLines.slice(2).map(parseRow);
      let html = '<div class="md-table-wrap"><table class="md-table"><thead><tr>';
      html += headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("") + "</tr></thead><tbody>";
      html += rows.map((r) => `<tr>${headers.map((_, ci) => `<td>${escapeHtml(r[ci] ?? "")}</td>`).join("")}</tr>`).join("");
      html += "</tbody></table></div>";
      out.push(html);
    } else {
      const para = [];
      while (i < lines.length && !(lines[i].trim().startsWith("|") && i + 1 < lines.length && /^\|\s*---/.test(lines[i + 1].trim()))) {
        para.push(lines[i]);
        i++;
      }
      const joined = para.join("\n").trim();
      if (joined) out.push(`<div class="content-view">${escapeHtml(joined)}</div>`);
    }
  }
  return out.join("");
}

function paintOpenView() {
  if (!lastOpened) return;
  const { data } = lastOpened;
  const body = el("openBody");
  const warnWrap = document.createElement("div");
  renderWarnings(data.warnings, warnWrap);
  body.innerHTML = `
    <div class="badges" style="margin-top:0;">
      <span class="pill info">${escapeHtml(data.kind)}</span>
      <span class="pill">${data.date ? "date: " + escapeHtml(data.date) : "undated"}</span>
      <span class="pill">${data.content.length} chars</span>
    </div>
  `;
  if (warnWrap.innerHTML) body.appendChild(warnWrap);
  const contentHolder = document.createElement("div");
  if (showRaw) {
    contentHolder.className = "content-view raw";
    contentHolder.textContent = data.content;
  } else {
    contentHolder.innerHTML = renderFormattedContent(data.content);
  }
  body.appendChild(contentHolder);
}

async function runOpen(url, sliceId) {
  el("openMeta").textContent = "Opening...";
  el("openBody").innerHTML = '<div class="empty">Loading slice content...</div>';
  try {
    const { data, ms, bytes } = await callApi("/open", { contract: CONTRACT, url, slice_id: sliceId });
    lastOpened = { data, ms, bytes };
    el("openMeta").textContent = `${ms} ms · ${(bytes / 1024).toFixed(1)} KiB`;
    el("toggleRawBtn").style.display = "inline-block";
    paintOpenView();
  } catch (err) {
    el("openMeta").textContent = "Error";
    el("openBody").innerHTML = `<div class="warning-box injection">${escapeHtml(err.message)}</div>`;
  }
}

el("findForm").addEventListener("submit", (e) => runFind(e, false));
el("autoRunBtn").addEventListener("click", () => runFind(null, true));
el("directInspectBtn").addEventListener("click", () => {
  const u = el("directUrlInput").value.trim();
  if (u) runInspect(u, false);
});
el("roleInput").addEventListener("change", () => {
  el("customRoleRow").style.display = el("roleInput").value === "custom" ? "flex" : "none";
});
el("apiBaseInput").addEventListener("change", checkHealth);
el("toggleRawBtn").addEventListener("click", () => {
  showRaw = !showRaw;
  el("toggleRawBtn").textContent = showRaw ? "Formatted View" : "Raw Markdown";
  paintOpenView();
});
document.querySelectorAll(".presets button[data-q]").forEach((btn) => {
  btn.addEventListener("click", () => {
    el("queryInput").value = btn.dataset.q;
    el("roleInput").value = btn.dataset.role || "";
    el("customRoleRow").style.display = "none";
    runFind(null, true);
  });
});

checkHealth();
