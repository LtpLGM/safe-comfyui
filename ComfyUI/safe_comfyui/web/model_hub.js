import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CSS_ID = "safe-comfyui-model-hub-css";
const NODE_REFRESH_DEBOUNCE_MS = 250;

// Track completed download tasks that have already triggered a ComfyUI node-list refresh.
const refreshedDownloadTaskIds = new Set();
let nodeRefreshTimer = null;
let nodeRefreshInFlight = false;
let nodeRefreshPending = false;
let nodeRefreshApp = null;

async function runComfyNodeModelsRefresh(appInstance) {
  const targetApp = appInstance || app;
  if (!targetApp) return;

  const executeCmd = targetApp.extensionManager?.command?.execute;
  if (typeof executeCmd === "function") {
    try {
      await executeCmd.call(
        targetApp.extensionManager.command,
        "Comfy.RefreshNodeDefinitions"
      );
      return;
    } catch (err) {
      console.warn("[Safe-ComfyUI] Comfy.RefreshNodeDefinitions failed, falling back:", err);
    }
  }

  if (typeof targetApp.reloadNodeDefs === "function") {
    await targetApp.reloadNodeDefs();
  } else if (typeof targetApp.refreshComboInNodes === "function") {
    await targetApp.refreshComboInNodes();
  }
}

async function flushComfyNodeModelsRefresh() {
  if (nodeRefreshInFlight) {
    nodeRefreshPending = true;
    return;
  }
  nodeRefreshInFlight = true;
  try {
    do {
      nodeRefreshPending = false;
      try {
        await runComfyNodeModelsRefresh(nodeRefreshApp);
      } catch (err) {
        console.warn("[Safe-ComfyUI] Failed to refresh ComfyUI node model lists:", err);
      }
    } while (nodeRefreshPending);
  } finally {
    nodeRefreshInFlight = false;
  }
}

function scheduleComfyNodeModelsRefresh(appInstance, taskId) {
  if (taskId) {
    if (refreshedDownloadTaskIds.has(taskId)) return;
    refreshedDownloadTaskIds.add(taskId);
    if (refreshedDownloadTaskIds.size > 500) {
      const oldest = refreshedDownloadTaskIds.values().next().value;
      if (oldest !== undefined) refreshedDownloadTaskIds.delete(oldest);
    }
  }
  if (appInstance) {
    nodeRefreshApp = appInstance;
  }
  if (nodeRefreshTimer) {
    clearTimeout(nodeRefreshTimer);
  }
  nodeRefreshTimer = setTimeout(() => {
    nodeRefreshTimer = null;
    void flushComfyNodeModelsRefresh();
  }, NODE_REFRESH_DEBOUNCE_MS);
}

function ensureStylesheet() {
  if (document.getElementById(CSS_ID)) return;
  const link = document.createElement("link");
  link.id = CSS_ID;
  link.rel = "stylesheet";
  link.href = "/extensions/safe_comfyui/model_hub.css";
  document.head.appendChild(link);
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return "未知大小";
  const val = Number(bytes);
  if (val < 1024) return `${val} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let num = val / 1024;
  let idx = 0;
  while (num >= 1024 && idx < units.length - 1) {
    num /= 1024;
    idx += 1;
  }
  return `${num.toFixed(num >= 100 ? 1 : 2)} ${units[idx]}`;
}

function formatSpeed(bps) {
  if (!bps || bps <= 0) return "";
  return `${formatBytes(bps)}/s`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Global singleton context-menu popover helper
let activeContextMenu = null;
let activeContextCleanup = null;

function closeContextMenu() {
  if (activeContextMenu) {
    activeContextMenu.remove();
    activeContextMenu = null;
  }
  if (activeContextCleanup) {
    activeContextCleanup();
    activeContextCleanup = null;
  }
}

function openContextMenu(anchorEl, title, items) {
  closeContextMenu();
  const menu = document.createElement("div");
  menu.className = "scy-context-menu";

  const header = document.createElement("div");
  header.className = "scy-context-title";
  header.textContent = title;
  menu.appendChild(header);

  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scy-context-item";
    btn.disabled = Boolean(item.disabled);
    const labelSpan = document.createElement("span");
    labelSpan.textContent = item.label;
    btn.appendChild(labelSpan);

    if (item.badge) {
      const badge = document.createElement("span");
      badge.className = "scy-context-rec";
      badge.textContent = item.badge;
      btn.appendChild(badge);
    }

    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeContextMenu();
      item.onSelect?.();
    });
    menu.appendChild(btn);
  }

  document.body.appendChild(menu);

  // Position near anchor button while keeping within viewport
  const rect = anchorEl.getBoundingClientRect();
  const menuRect = menu.getBoundingClientRect();
  let left = rect.right - menuRect.width;
  if (left < 8) left = Math.min(rect.left, window.innerWidth - menuRect.width - 8);
  let top = rect.bottom + 4;
  if (top + menuRect.height > window.innerHeight - 8) {
    top = Math.max(8, rect.top - menuRect.height - 4);
  }
  menu.style.left = `${Math.max(8, left)}px`;
  menu.style.top = `${Math.max(8, top)}px`;

  const onDocClick = (ev) => {
    if (!menu.contains(ev.target)) closeContextMenu();
  };
  const onKeyDown = (ev) => {
    if (ev.key === "Escape") closeContextMenu();
  };
  setTimeout(() => {
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
  }, 0);

  activeContextMenu = menu;
  activeContextCleanup = () => {
    document.removeEventListener("mousedown", onDocClick);
    document.removeEventListener("keydown", onKeyDown);
  };
}

class ModelHubController {
  constructor(rootEl) {
    this.rootEl = rootEl;
    this.state = {
      loadingLocal: false,
      localError: "",
      categories: [],
      availableCategories: [],
      counts: { total: 0, local: 0, synced: 0, local_only: 0, remote_only: 0 },
      primaryRepo: { configured: false, repo: "", provider: "auto", revision: "", synced: false, error: null },
      configuredTokens: {},
      concurrency: { max_downloads: 3, chunks_per_file: 6 },
      collapsedCats: new Set(),

      // Local filters
      searchText: "",
      extFilter: "all",
      syncFilter: "all",

      // Pull from remote repo / Civitai panel
      showPullPanel: false,
      pullProvider: "auto",
      pullRepo: "",
      pullRevision: "",
      pullMode: "extensions", // extensions | scy_models
      pullEndpoint: "",
      pullToken: "",
      showAdvanced: false,
      inspecting: false,
      inspectError: "",
      inspectResult: null,

      // Active & recent transfers
      transfers: [],
      showTransfersDetail: false,
    };

    this._pollTimer = null;
    this._wsHandler = (ev) => this._onTransferProgress(ev.detail);
    api.addEventListener("safe_comfyui.transfer_progress", this._wsHandler);
  }

  destroy() {
    closeContextMenu();
    api.removeEventListener("safe_comfyui.transfer_progress", this._wsHandler);
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = null;
    }
  }

  async init() {
    this.render();
    await Promise.all([this.loadLocalModels(false), this.loadTransfers()]);
    this._pollTimer = setInterval(() => {
      const hasActive = this.state.transfers.some((t) =>
        ["queued", "encrypting", "downloading", "uploading"].includes(t.status)
      );
      if (hasActive) {
        this.loadTransfers();
      }
    }, 2500);
  }

  _onTransferProgress(task) {
    if (!task || !task.task_id) return;
    const idx = this.state.transfers.findIndex((t) => t.task_id === task.task_id);
    const prevStatus = idx >= 0 ? this.state.transfers[idx].status : null;
    if (idx >= 0) {
      this.state.transfers[idx] = task;
    } else {
      this.state.transfers.unshift(task);
    }
    if (prevStatus !== "completed" && task.status === "completed") {
      this.loadLocalModels(task.direction === "upload");
    } else {
      this.render();
    }
  }

  async loadLocalModels(refreshPrimary = false) {
    this.state.loadingLocal = true;
    this.state.localError = "";
    this.render();
    try {
      const query = refreshPrimary ? "?refresh_primary=1" : "";
      const res = await api.fetchApi(`/safe_comfyui/models/local${query}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.state.categories = data.categories || [];
      this.state.availableCategories = data.available_categories || [];
      this.state.counts = data.counts || this.state.counts;
      this.state.primaryRepo = data.primary_repo || this.state.primaryRepo;
      this.state.configuredTokens = data.configured_tokens || {};
      this.state.concurrency = data.concurrency || this.state.concurrency;
    } catch (err) {
      this.state.localError = String(err?.message || err);
    } finally {
      this.state.loadingLocal = false;
      this.render();
    }
  }

  async loadTransfers() {
    try {
      const res = await api.fetchApi("/safe_comfyui/models/transfers");
      if (!res.ok) return;
      const data = await res.json();
      const prevActive = new Set(
        this.state.transfers
          .filter((t) => ["queued", "encrypting", "downloading", "uploading"].includes(t.status))
          .map((t) => t.task_id)
      );
      this.state.transfers = data.tasks || [];
      const newlyCompleted = this.state.transfers.filter(
        (t) => prevActive.has(t.task_id) && t.status === "completed"
      );
      if (newlyCompleted.length > 0) {
        for (const task of newlyCompleted) {
          if (task.direction === "download") {
            scheduleComfyNodeModelsRefresh(app, task.task_id);
          }
        }
        await this.loadLocalModels(true);
        return;
      }
      this.render();
    } catch {
      // ignore transient poll errors
    }
  }

  async inspectRepo() {
    const repo = this.state.pullRepo.trim();
    if (!repo) {
      this.state.inspectError = "请输入仓库地址（如 owner/repo 或完整 URL）或 Civitai 链接";
      this.render();
      return;
    }
    this.state.inspecting = true;
    this.state.inspectError = "";
    this.state.inspectResult = null;
    this.render();

    try {
      const res = await api.fetchApi("/safe_comfyui/models/repo/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repo,
          provider: this.state.pullProvider,
          mode: this.state.pullMode,
          revision: this.state.pullRevision.trim() || undefined,
          endpoint: this.state.pullEndpoint.trim() || undefined,
          token: this.state.pullToken.trim() || undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.state.inspectResult = data;
    } catch (err) {
      this.state.inspectError = String(err?.message || err);
    } finally {
      this.state.inspecting = false;
      this.render();
    }
  }

  async startDownload(fileObj, targetCategory) {
    try {
      const res = await api.fetchApi("/safe_comfyui/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: fileObj.provider || "huggingface",
          download_url: fileObj.download_url,
          target_category: targetCategory,
          relative_subpath: fileObj.relative_subpath || fileObj.relative_path || fileObj.name,
          name: fileObj.name,
          size: fileObj.size,
          token: this.state.pullToken.trim() || undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      if (data.task) this._onTransferProgress(data.task);
    } catch (err) {
      this.state.localError = `下载启动失败: ${err?.message || err}`;
      this.render();
    }
  }

  async startUpload(modelObj, uploadMode) {
    try {
      const res = await api.fetchApi("/safe_comfyui/models/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category: modelObj.category,
          relative_path: modelObj.relative_path,
          upload_mode: uploadMode,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      if (data.task) this._onTransferProgress(data.task);
    } catch (err) {
      this.state.localError = `上传启动失败: ${err?.message || err}`;
      this.render();
    }
  }

  async cancelTransfer(taskId) {
    try {
      const res = await api.fetchApi(`/safe_comfyui/models/transfers/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
      });
      const data = await res.json();
      if (res.ok && data.task) {
        this._onTransferProgress(data.task);
      }
    } catch {
      // ignore
    }
  }

  findActiveTaskFor(direction, category, relativePath, name) {
    return this.state.transfers.find((t) => {
      if (t.direction !== direction) return false;
      if (!["queued", "encrypting", "downloading", "uploading"].includes(t.status)) return false;
      if (category && t.category === category && t.relative_path === relativePath) return true;
      if (!category && t.name === name) return true;
      return false;
    });
  }

  openCategoryPicker(anchorEl, fileObj) {
    const rec = fileObj.recommended_category || "checkpoints";
    const cats = [...this.state.availableCategories];
    if (!cats.includes(rec)) cats.unshift(rec);
    // Put recommended category first for quick selection
    cats.sort((a, b) => (a === rec ? -1 : b === rec ? 1 : 0));

    openContextMenu(
      anchorEl,
      "选择下载到的本地目录",
      cats.map((cat) => ({
        label: cat,
        badge: cat === rec ? "推荐" : null,
        onSelect: () => this.startDownload(fileObj, cat),
      }))
    );
  }

  openUploadTypePicker(anchorEl, modelObj) {
    const isAlreadySenc = Boolean(modelObj.is_encrypted || (modelObj.ext || "").toLowerCase() === ".senc");
    openContextMenu(anchorEl, "选择上传到主远程仓库的方式", [
      {
        label: isAlreadySenc ? "原样上传 (.senc)" : "原样上传（保持原格式）",
        badge: isAlreadySenc ? "已加密" : null,
        onSelect: () => this.startUpload(modelObj, "raw"),
      },
      {
        label: "加密为 .senc 后上传",
        badge: isAlreadySenc ? "已是.senc" : "安全加密",
        disabled: isAlreadySenc,
        onSelect: () => this.startUpload(modelObj, "encrypt_senc"),
      },
    ]);
  }

  _looksLikeCivitaiInput() {
    if (this.state.pullProvider === "civitai") return true;
    return /civitai\.(com|red)/i.test(this.state.pullRepo);
  }

  _buildProgressEl(task) {
    const wrap = document.createElement("div");
    wrap.className = "scy-progress-wrap";

    const track = document.createElement("div");
    track.className = "scy-progress-track";
    const fill = document.createElement("div");
    fill.className = `scy-progress-fill ${task.direction === "upload" ? "upload" : ""}`;
    fill.style.width = `${Math.max(2, Math.min(100, task.progress || 0))}%`;
    track.appendChild(fill);
    wrap.appendChild(track);

    const statusMap = {
      queued: "排队中",
      encrypting: "正在加密为 .senc...",
      downloading: task.chunks > 1 ? `并行下载中 (${task.chunks} 路分片)` : "下载中",
      uploading: "上传中...",
      completed: "已完成",
      failed: `失败: ${task.error || ""}`,
      cancelled: "已取消",
    };

    const info = document.createElement("div");
    info.className = "scy-progress-text";
    const leftText = `${statusMap[task.status] || task.status} ${task.progress ? `${task.progress}%` : ""}`;
    const rightParts = [];
    if (task.total_bytes) {
      rightParts.push(`${formatBytes(task.transferred_bytes)} / ${formatBytes(task.total_bytes)}`);
    } else if (task.transferred_bytes) {
      rightParts.push(formatBytes(task.transferred_bytes));
    }
    const spd = formatSpeed(task.speed_bps);
    if (spd) rightParts.push(spd);

    info.innerHTML = `<span>${escapeHtml(leftText)}</span><span>${escapeHtml(rightParts.join(" · "))}</span>`;
    wrap.appendChild(info);
    return wrap;
  }

  render() {
    const root = this.rootEl;
    if (!root) return;

    // Preserve scroll position of main scroll area
    const prevScroll = root.querySelector(".scy-scroll")?.scrollTop || 0;

    root.innerHTML = "";
    const container = document.createElement("div");
    container.className = "scy-hub";

    // 1. Header
    const header = document.createElement("div");
    header.className = "scy-header";
    header.innerHTML = `
      <div class="scy-title">
        <i class="mdi mdi-shield-lock-outline"></i>
        <span>模型仓库</span>
      </div>
    `;
    const headerActions = document.createElement("div");
    headerActions.className = "scy-header-actions";

    const refreshBtn = document.createElement("button");
    refreshBtn.type = "button";
    refreshBtn.className = "scy-btn scy-btn-sm";
    refreshBtn.title = "刷新本地模型与主远程仓库状态";
    refreshBtn.disabled = this.state.loadingLocal;
    refreshBtn.innerHTML = `<i class="mdi mdi-refresh"></i>`;
    refreshBtn.addEventListener("click", () => this.loadLocalModels(true));

    const pullToggleBtn = document.createElement("button");
    pullToggleBtn.type = "button";
    pullToggleBtn.className = `scy-btn scy-btn-sm ${this.state.showPullPanel ? "" : "scy-btn-primary"}`;
    pullToggleBtn.innerHTML = this.state.showPullPanel
      ? `<i class="mdi mdi-close"></i><span>收起拉取</span>`
      : `<i class="mdi mdi-cloud-download-outline"></i><span>从仓库拉取权重</span>`;
    pullToggleBtn.addEventListener("click", () => {
      this.state.showPullPanel = !this.state.showPullPanel;
      this.render();
    });

    headerActions.appendChild(refreshBtn);
    headerActions.appendChild(pullToggleBtn);
    header.appendChild(headerActions);
    container.appendChild(header);

    // 2. Primary Remote Repo Read-Only Status Bar
    if (this.state.primaryRepo.configured) {
      const pbar = document.createElement("div");
      pbar.className = "scy-primary-bar";
      pbar.innerHTML = `
        <div class="scy-primary-top">
          <span class="scy-primary-repo-name" title="${escapeHtml(this.state.primaryRepo.repo)}">
            <i class="mdi mdi-source-repository"></i> 主仓库: ${escapeHtml(this.state.primaryRepo.repo)}
          </span>
          <span class="scy-badge">${escapeHtml(this.state.primaryRepo.provider || "auto")}</span>
        </div>
        <div class="scy-legend">
          <span><i class="scy-legend-dot scy-dot-synced"></i>已同步 (${this.state.counts.synced || 0})</span>
          <span><i class="scy-legend-dot scy-dot-remote"></i>仅远端 (${this.state.counts.remote_only || 0})</span>
          <span><i class="scy-legend-dot scy-dot-local"></i>仅本地 (${this.state.counts.local_only || 0})</span>
        </div>
      `;
      container.appendChild(pbar);
      if (this.state.primaryRepo.error) {
        const perr = document.createElement("div");
        perr.className = "scy-banner-error";
        perr.textContent = `主远程仓库同步失败: ${this.state.primaryRepo.error}`;
        container.appendChild(perr);
      }
    }

    if (this.state.localError) {
      const errDiv = document.createElement("div");
      errDiv.className = "scy-banner-error";
      errDiv.textContent = this.state.localError;
      container.appendChild(errDiv);
    }

    // 3. Active Transfers Summary Strip
    const activeTasks = this.state.transfers.filter((t) =>
      ["queued", "encrypting", "downloading", "uploading"].includes(t.status)
    );
    if (this.state.transfers.length > 0) {
      const tbar = document.createElement("div");
      tbar.className = "scy-transfers-bar";

      const thdr = document.createElement("div");
      thdr.className = "scy-transfers-header";
      thdr.innerHTML = `
        <span><i class="mdi mdi-swap-vertical"></i> 传输队列：进行中 <b>${activeTasks.length}</b> / 历史 ${this.state.transfers.length}（并行 ${this.state.concurrency.max_downloads} 文件 · ${this.state.concurrency.chunks_per_file} 路分片）</span>
        <span>${this.state.showTransfersDetail ? "收起 ▴" : "展开 ▾"}</span>
      `;
      thdr.addEventListener("click", () => {
        this.state.showTransfersDetail = !this.state.showTransfersDetail;
        this.render();
      });
      tbar.appendChild(thdr);

      if (this.state.showTransfersDetail) {
        const tlist = document.createElement("div");
        tlist.className = "scy-transfers-list";
        for (const t of this.state.transfers.slice(0, 20)) {
          const item = document.createElement("div");
          item.className = "scy-transfer-item";

          const top = document.createElement("div");
          top.className = "scy-transfer-top";
          const nameEl = document.createElement("span");
          nameEl.className = "scy-model-name";
          nameEl.textContent = `${t.direction === "upload" ? "↑" : "↓"} [${t.category}] ${t.name}`;
          top.appendChild(nameEl);

          if (["queued", "encrypting", "downloading", "uploading"].includes(t.status)) {
            const cbtn = document.createElement("button");
            cbtn.type = "button";
            cbtn.className = "scy-btn scy-btn-sm scy-btn-danger";
            cbtn.textContent = "取消";
            cbtn.addEventListener("click", () => this.cancelTransfer(t.task_id));
            top.appendChild(cbtn);
          }
          item.appendChild(top);
          item.appendChild(this._buildProgressEl(t));
          tlist.appendChild(item);
        }
        tbar.appendChild(tlist);
      }
      container.appendChild(tbar);
    }

    // 4. Pull From Remote Repo / Civitai Panel
    if (this.state.showPullPanel) {
      container.appendChild(this._renderPullPanel());
    }

    // 5. Local Filter Toolbar
    const filters = document.createElement("div");
    filters.className = "scy-filters";

    const searchInput = document.createElement("input");
    searchInput.type = "text";
    searchInput.className = "scy-input";
    searchInput.placeholder = "搜索本地/主仓库模型名称或分类...";
    searchInput.value = this.state.searchText;
    searchInput.addEventListener("input", (ev) => {
      this.state.searchText = ev.target.value;
      this.render();
    });
    filters.appendChild(searchInput);

    const extChips = document.createElement("div");
    extChips.className = "scy-chip-row";
    for (const opt of [
      { key: "all", label: "全部格式" },
      { key: ".senc", label: ".senc" },
      { key: ".safetensors", label: ".safetensors" },
      { key: ".gguf", label: ".gguf" },
      { key: ".ckpt", label: ".ckpt" },
    ]) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `scy-chip ${this.state.extFilter === opt.key ? "active" : ""}`;
      chip.textContent = opt.label;
      chip.addEventListener("click", () => {
        this.state.extFilter = opt.key;
        this.render();
      });
      extChips.appendChild(chip);
    }
    filters.appendChild(extChips);

    if (this.state.primaryRepo.configured && this.state.primaryRepo.synced) {
      const syncChips = document.createElement("div");
      syncChips.className = "scy-chip-row";
      for (const opt of [
        { key: "all", label: "全部状态" },
        { key: "remote_only", label: "仅远端 (灰)" },
        { key: "local_only", label: "仅本地 (橘)" },
        { key: "synced", label: "已同步" },
      ]) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = `scy-chip ${this.state.syncFilter === opt.key ? "active" : ""}`;
        chip.textContent = opt.label;
        chip.addEventListener("click", () => {
          this.state.syncFilter = opt.key;
          this.render();
        });
        syncChips.appendChild(chip);
      }
      filters.appendChild(syncChips);
    }
    container.appendChild(filters);

    // 6. Main Scrollable Area (Remote Inspect Results + Local Models View)
    const scroll = document.createElement("div");
    scroll.className = "scy-scroll";

    if (this.state.showPullPanel && this.state.inspectResult) {
      scroll.appendChild(this._renderInspectResults(this.state.inspectResult));
    }

    scroll.appendChild(this._renderLocalModelsSection());
    container.appendChild(scroll);

    root.appendChild(container);
    scroll.scrollTop = prevScroll;
  }

  _renderPullPanel() {
    const panel = document.createElement("div");
    panel.className = "scy-pull-panel";

    // Row 1: Provider + Repo/URL input
    const row1 = document.createElement("div");
    row1.className = "scy-form-row";

    const provSelect = document.createElement("select");
    provSelect.className = "scy-select";
    for (const opt of [
      { v: "auto", t: "自动识别" },
      { v: "huggingface", t: "HuggingFace" },
      { v: "modelscope", t: "ModelScope" },
      { v: "github", t: "GitHub" },
      { v: "civitai", t: "Civitai (.com/.red)" },
      { v: "git", t: "通用 Git" },
    ]) {
      const o = document.createElement("option");
      o.value = opt.v;
      o.textContent = opt.t;
      if (this.state.pullProvider === opt.v) o.selected = true;
      provSelect.appendChild(o);
    }
    provSelect.addEventListener("change", (ev) => {
      this.state.pullProvider = ev.target.value;
      this.render();
    });

    const repoInput = document.createElement("input");
    repoInput.type = "text";
    repoInput.className = "scy-input";
    repoInput.placeholder = "owner/repo、HF/ModelScope/GitHub/Git 或 Civitai 网址";
    repoInput.value = this.state.pullRepo;
    repoInput.addEventListener("input", (ev) => {
      this.state.pullRepo = ev.target.value;
    });
    repoInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") this.inspectRepo();
    });

    row1.appendChild(provSelect);
    row1.appendChild(repoInput);
    panel.appendChild(row1);

    // Row 2: Mode selector (hidden when clearly a Civitai URL)
    const isCivitai = this._looksLikeCivitaiInput();
    if (!isCivitai) {
      const modeRow = document.createElement("div");
      modeRow.className = "scy-mode-group";

      const m1 = document.createElement("button");
      m1.type = "button";
      m1.className = `scy-mode-btn ${this.state.pullMode === "extensions" ? "active" : ""}`;
      m1.textContent = "模式1：遍历权重扩展名";
      m1.title = "遍历 .safetensors / .gguf / .ckpt / .senc";
      m1.addEventListener("click", () => {
        this.state.pullMode = "extensions";
        this.render();
      });

      const m2 = document.createElement("button");
      m2.type = "button";
      m2.className = `scy-mode-btn ${this.state.pullMode === "scy_models" ? "active" : ""}`;
      m2.textContent = "模式2：读取 scy_models 目录";
      m2.title = "读取仓库 scy_models/ 下按 ComfyUI 分类组织的权重";
      m2.addEventListener("click", () => {
        this.state.pullMode = "scy_models";
        this.render();
      });

      modeRow.appendChild(m1);
      modeRow.appendChild(m2);
      panel.appendChild(modeRow);
    } else {
      const hint = document.createElement("div");
      hint.className = "scy-hint";
      hint.textContent = "已识别 Civitai 链接：将自动检测 Model 主页（列出全部权重）或具体权重/版本链接。";
      panel.appendChild(hint);
    }

    // Row 3: Advanced toggle + Read button
    const row3 = document.createElement("div");
    row3.className = "scy-form-row";
    row3.style.justifyContent = "space-between";

    const advToggle = document.createElement("span");
    advToggle.className = "scy-advanced-toggle";
    advToggle.textContent = this.state.showAdvanced ? "高级选项（分支/镜像/Token）▴" : "高级选项（分支/镜像/Token）▾";
    advToggle.addEventListener("click", () => {
      this.state.showAdvanced = !this.state.showAdvanced;
      this.render();
    });

    const readBtn = document.createElement("button");
    readBtn.type = "button";
    readBtn.className = "scy-btn scy-btn-primary";
    readBtn.disabled = this.state.inspecting;
    readBtn.innerHTML = this.state.inspecting
      ? `<i class="mdi mdi-loading mdi-spin"></i><span>读取中...</span>`
      : `<i class="mdi mdi-magnify"></i><span>读取权重列表</span>`;
    readBtn.addEventListener("click", () => this.inspectRepo());

    row3.appendChild(advToggle);
    row3.appendChild(readBtn);
    panel.appendChild(row3);

    if (this.state.showAdvanced) {
      const adv = document.createElement("div");
      adv.className = "scy-advanced-box";

      const revInput = document.createElement("input");
      revInput.type = "text";
      revInput.className = "scy-input";
      revInput.placeholder = "可选分支 / Revision（如 main / master）";
      revInput.value = this.state.pullRevision;
      revInput.addEventListener("input", (ev) => {
        this.state.pullRevision = ev.target.value;
      });
      adv.appendChild(revInput);

      const epInput = document.createElement("input");
      epInput.type = "text";
      epInput.className = "scy-input";
      epInput.placeholder = "可选 HF 自定义镜像 Endpoint（如 https://hf-mirror.com）";
      epInput.value = this.state.pullEndpoint;
      epInput.addEventListener("input", (ev) => {
        this.state.pullEndpoint = ev.target.value;
      });
      adv.appendChild(epInput);

      const tokInput = document.createElement("input");
      tokInput.type = "password";
      tokInput.className = "scy-input";
      tokInput.placeholder = "可选临时 Access Token（启动参数已配置时可留空）";
      tokInput.value = this.state.pullToken;
      tokInput.addEventListener("input", (ev) => {
        this.state.pullToken = ev.target.value;
      });
      adv.appendChild(tokInput);

      const configuredList = Object.entries(this.state.configuredTokens)
        .filter(([, ok]) => ok)
        .map(([k]) => k);
      if (configuredList.length > 0) {
        const thint = document.createElement("div");
        thint.className = "scy-hint";
        thint.textContent = `启动参数已配置默认 Token：${configuredList.join("、")}`;
        adv.appendChild(thint);
      }

      panel.appendChild(adv);
    }

    if (this.state.inspectError) {
      const err = document.createElement("div");
      err.className = "scy-banner-error";
      err.style.margin = "0";
      err.textContent = this.state.inspectError;
      panel.appendChild(err);
    }

    return panel;
  }

  _renderInspectResults(res) {
    const section = document.createElement("div");
    section.style.marginBottom = "12px";

    const header = document.createElement("div");
    header.className = "scy-section-title";
    const modeLabel =
      res.mode === "civitai_model"
        ? `Civitai 模型（${res.civitai_host}）· 请选择具体权重`
        : res.mode === "civitai_version"
          ? `Civitai 具体权重（${res.civitai_host}）`
          : res.mode === "scy_models"
            ? "scy_models 分类权重"
            : "仓库权重文件";

    header.innerHTML = `
      <span>${escapeHtml(res.model_name || res.repo_id)} · ${escapeHtml(modeLabel)} (${res.files.length})</span>
    `;
    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "scy-btn scy-btn-sm";
    clearBtn.textContent = "清空结果";
    clearBtn.addEventListener("click", () => {
      this.state.inspectResult = null;
      this.render();
    });
    header.appendChild(clearBtn);
    section.appendChild(header);

    if (res.provider === "civitai") {
      const info = document.createElement("div");
      info.className = "scy-banner-info";
      info.style.margin = "0 0 8px 0";
      const kindText =
        res.civitai_kind === "model"
          ? `检测到 Model 主页（共 ${res.files.length} 个权重文件），请在下方选择具体权重下载`
          : `检测到具体权重/版本链接`;
      info.textContent = `${kindText}${res.model_type ? ` · 类型: ${res.model_type}` : ""}${res.recommended_category ? ` · 推荐目录: ${res.recommended_category}` : ""}`;
      section.appendChild(info);
    }

    for (const warn of res.warnings || []) {
      const wdiv = document.createElement("div");
      wdiv.className = "scy-banner-error";
      wdiv.style.margin = "0 0 6px 0";
      wdiv.textContent = warn;
      section.appendChild(wdiv);
    }

    if (!res.files || res.files.length === 0) {
      const empty = document.createElement("div");
      empty.className = "scy-empty";
      empty.textContent = "未找到符合条件的权重文件。";
      section.appendChild(empty);
      return section;
    }

    // Group by category for Mode 2 (scy_models), flat list for Mode 1 & Civitai
    if (res.mode === "scy_models") {
      const grouped = new Map();
      for (const f of res.files) {
        const cat = f.category || "checkpoints";
        if (!grouped.has(cat)) grouped.set(cat, []);
        grouped.get(cat).push(f);
      }
      for (const [cat, files] of grouped.entries()) {
        const box = document.createElement("div");
        box.className = "scy-cat-group";
        const ch = document.createElement("div");
        ch.className = "scy-cat-header";
        ch.innerHTML = `<span><i class="mdi mdi-folder-outline"></i> ${escapeHtml(cat)}</span><span class="scy-cat-count">${files.length}</span>`;
        box.appendChild(ch);

        const list = document.createElement("div");
        list.className = "scy-model-list";
        for (const f of files) {
          list.appendChild(this._renderRemoteFileRow(f, true));
        }
        box.appendChild(list);
        section.appendChild(box);
      }
    } else {
      const box = document.createElement("div");
      box.className = "scy-cat-group";
      const list = document.createElement("div");
      list.className = "scy-model-list";
      for (const f of res.files) {
        list.appendChild(this._renderRemoteFileRow(f, false));
      }
      box.appendChild(list);
      section.appendChild(box);
    }

    return section;
  }

  _renderRemoteFileRow(fileObj, isScyModelsMode) {
    const row = document.createElement("div");
    row.className = "scy-model-row";

    const main = document.createElement("div");
    main.className = "scy-model-main";

    const nameWrap = document.createElement("div");
    nameWrap.className = "scy-model-name-wrap";

    const nameEl = document.createElement("span");
    nameEl.className = "scy-model-name";
    nameEl.textContent = fileObj.name;
    nameEl.title = fileObj.path;
    nameWrap.appendChild(nameEl);

    const actionWrap = document.createElement("div");
    actionWrap.className = "scy-model-action";

    const activeTask = this.findActiveTaskFor(
      "download",
      isScyModelsMode ? fileObj.category : null,
      fileObj.relative_subpath || fileObj.name,
      fileObj.name
    );

    if (activeTask) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "scy-btn scy-btn-sm scy-btn-danger";
      cancelBtn.textContent = "取消";
      cancelBtn.addEventListener("click", () => this.cancelTransfer(activeTask.task_id));
      actionWrap.appendChild(cancelBtn);
    } else {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "scy-btn scy-btn-sm scy-btn-download";
      if (isScyModelsMode) {
        dlBtn.innerHTML = `<i class="mdi mdi-download"></i><span>下载</span>`;
        dlBtn.title = `下载到 ${fileObj.category}（右键可改选目录）`;
        dlBtn.addEventListener("click", () => this.startDownload(fileObj, fileObj.category));
        dlBtn.addEventListener("contextmenu", (ev) => {
          ev.preventDefault();
          this.openCategoryPicker(dlBtn, fileObj);
        });
      } else {
        dlBtn.innerHTML = `<i class="mdi mdi-download"></i><span>下载 ▾</span>`;
        dlBtn.title = "点击选择目标目录分类并下载";
        dlBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          this.openCategoryPicker(dlBtn, fileObj);
        });
      }
      actionWrap.appendChild(dlBtn);
    }

    main.appendChild(nameWrap);
    main.appendChild(actionWrap);
    row.appendChild(main);

    // Meta line
    const meta = document.createElement("div");
    meta.className = "scy-model-meta";
    const badges = [];
    if (fileObj.is_encrypted) {
      badges.push(`<span class="scy-badge scy-badge-senc"><i class="mdi mdi-lock"></i> SENC</span>`);
    } else if (fileObj.ext) {
      badges.push(`<span class="scy-badge">${escapeHtml(fileObj.ext.replace(".", ""))}</span>`);
    }
    if (fileObj.version_name) {
      badges.push(`<span class="scy-badge scy-badge-civitai">${escapeHtml(fileObj.version_name)}</span>`);
    }
    if (fileObj.base_model) {
      badges.push(`<span class="scy-badge">${escapeHtml(fileObj.base_model)}</span>`);
    }
    if (fileObj.is_primary) {
      badges.push(`<span class="scy-badge scy-badge-primary-file">主权重</span>`);
    }
    badges.push(`<span>${escapeHtml(formatBytes(fileObj.size))}</span>`);
    if (fileObj.path && fileObj.path !== fileObj.name) {
      badges.push(`<span title="${escapeHtml(fileObj.path)}">${escapeHtml(fileObj.path)}</span>`);
    }
    meta.innerHTML = badges.join("");
    row.appendChild(meta);

    if (activeTask) {
      row.appendChild(this._buildProgressEl(activeTask));
    }

    return row;
  }

  _renderLocalModelsSection() {
    const wrapper = document.createElement("div");

    const title = document.createElement("div");
    title.className = "scy-section-title";
    title.innerHTML = `
      <span>硬盘模型目录 (${this.state.counts.total || 0})</span>
      <span class="scy-hint">${this.state.loadingLocal ? "扫描中..." : ""}</span>
    `;
    wrapper.appendChild(title);

    const search = this.state.searchText.trim().toLowerCase();
    const extFilter = this.state.extFilter;
    const syncFilter = this.state.syncFilter;

    let renderedCount = 0;

    for (const cat of this.state.categories) {
      const filteredModels = (cat.models || []).filter((m) => {
        if (extFilter !== "all" && (m.ext || "").toLowerCase() !== extFilter) {
          return false;
        }
        if (syncFilter !== "all" && m.sync_status !== syncFilter) {
          return false;
        }
        if (search) {
          const hay = `${cat.name} ${m.name} ${m.relative_path}`.toLowerCase();
          if (!hay.includes(search)) return false;
        }
        return true;
      });

      if (filteredModels.length === 0) continue;
      renderedCount += filteredModels.length;

      const group = document.createElement("div");
      group.className = "scy-cat-group";

      const isCollapsed = this.state.collapsedCats.has(cat.name);
      const ch = document.createElement("div");
      ch.className = "scy-cat-header";
      ch.title = (cat.folders || []).join("\n");
      ch.innerHTML = `
        <span><i class="mdi ${isCollapsed ? "mdi-chevron-right" : "mdi-chevron-down"}"></i> ${escapeHtml(cat.name)}</span>
        <span class="scy-cat-count">${filteredModels.length}</span>
      `;
      ch.addEventListener("click", () => {
        if (this.state.collapsedCats.has(cat.name)) {
          this.state.collapsedCats.delete(cat.name);
        } else {
          this.state.collapsedCats.add(cat.name);
        }
        this.render();
      });
      group.appendChild(ch);

      if (!isCollapsed) {
        const list = document.createElement("div");
        list.className = "scy-model-list";
        for (const model of filteredModels) {
          list.appendChild(this._renderLocalModelRow(model));
        }
        group.appendChild(list);
      }

      wrapper.appendChild(group);
    }

    if (renderedCount === 0 && !this.state.loadingLocal) {
      const empty = document.createElement("div");
      empty.className = "scy-empty";
      empty.textContent = search || extFilter !== "all" || syncFilter !== "all"
        ? "当前筛选条件下没有匹配的模型。"
        : "本地模型目录暂无权重文件，可点击上方「从仓库拉取权重」下载。";
      wrapper.appendChild(empty);
    }

    return wrapper;
  }

  _renderLocalModelRow(model) {
    const row = document.createElement("div");
    const statusClass =
      model.sync_status === "remote_only"
        ? "scy-status-remote-only"
        : model.sync_status === "local_only"
          ? "scy-status-local-only"
          : "scy-status-synced";
    row.className = `scy-model-row ${statusClass}`;

    const main = document.createElement("div");
    main.className = "scy-model-main";

    const nameWrap = document.createElement("div");
    nameWrap.className = "scy-model-name-wrap";

    const nameEl = document.createElement("span");
    nameEl.className = "scy-model-name";
    nameEl.textContent = model.relative_path || model.name;
    nameEl.title = model.full_path || model.remote_path || model.name;
    nameWrap.appendChild(nameEl);

    const actionWrap = document.createElement("div");
    actionWrap.className = "scy-model-action";

    const activeDl = this.findActiveTaskFor("download", model.category, model.relative_path, model.name);
    const activeUl = this.findActiveTaskFor("upload", model.category, model.relative_path, model.name);
    const activeTask = activeDl || activeUl;

    if (activeTask) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "scy-btn scy-btn-sm scy-btn-danger";
      cancelBtn.textContent = "取消";
      cancelBtn.addEventListener("click", () => this.cancelTransfer(activeTask.task_id));
      actionWrap.appendChild(cancelBtn);
    } else if (model.sync_status === "remote_only") {
      // Grey remote-only -> one-click download button at right end of model name column
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "scy-btn scy-btn-sm scy-btn-download";
      dlBtn.innerHTML = `<i class="mdi mdi-download"></i><span>下载</span>`;
      dlBtn.title = `从主远程仓库一键下载到 ${model.category}`;
      dlBtn.addEventListener("click", () =>
        this.startDownload(
          {
            provider: model.provider,
            download_url: model.download_url,
            relative_subpath: model.relative_path,
            name: model.name,
            size: model.size,
          },
          model.category
        )
      );
      actionWrap.appendChild(dlBtn);
    } else if (model.sync_status === "local_only") {
      // Orange local-only -> one-click upload button with context-menu type picker at right end
      const ulBtn = document.createElement("button");
      ulBtn.type = "button";
      ulBtn.className = "scy-btn scy-btn-sm scy-btn-upload";
      ulBtn.innerHTML = `<i class="mdi mdi-upload"></i><span>上传 ▾</span>`;
      ulBtn.title = "选择原样上传或加密为 .senc 后上传到主远程仓库";
      ulBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.openUploadTypePicker(ulBtn, model);
      });
      actionWrap.appendChild(ulBtn);
    }

    main.appendChild(nameWrap);
    main.appendChild(actionWrap);
    row.appendChild(main);

    const meta = document.createElement("div");
    meta.className = "scy-model-meta";
    const parts = [];
    if (model.is_encrypted) {
      parts.push(`<span class="scy-badge scy-badge-senc"><i class="mdi mdi-lock"></i> SENC</span>`);
    } else if (model.ext) {
      parts.push(`<span class="scy-badge">${escapeHtml(model.ext.replace(".", ""))}</span>`);
    }
    parts.push(`<span>${escapeHtml(formatBytes(model.size))}</span>`);
    if (model.sync_status === "synced") {
      parts.push(`<span class="scy-badge scy-badge-synced">已同步</span>`);
    } else if (model.sync_status === "remote_only") {
      parts.push(`<span>仅主仓库</span>`);
    } else if (model.sync_status === "local_only") {
      parts.push(`<span style="color:#fb923c">仅本地</span>`);
    }
    meta.innerHTML = parts.join("");
    row.appendChild(meta);

    if (activeTask) {
      row.appendChild(this._buildProgressEl(activeTask));
    }

    return row;
  }
}

app.registerExtension({
  name: "SafeComfyUI.ModelHub",
  async setup(appInstance) {
    ensureStylesheet();
    nodeRefreshApp = appInstance;
    let controller = null;

    // Persist globally so completed downloads refresh node dropdowns even when the sidebar tab is closed.
    api.addEventListener("safe_comfyui.transfer_progress", (ev) => {
      const task = ev?.detail;
      if (task && task.direction === "download" && task.status === "completed") {
        scheduleComfyNodeModelsRefresh(appInstance, task.task_id);
      }
    });

    appInstance.extensionManager.registerSidebarTab({
      id: "safe-comfyui-models",
      icon: "mdi mdi-cloud-download-outline",
      title: "Safe-ComfyUI 模型仓库",
      tooltip: "本地模型管理、多平台与 Civitai 权重拉取、主仓库同步",
      label: "模型仓库",
      type: "custom",
      render(el) {
        if (controller) {
          controller.destroy();
          controller = null;
        }
        controller = new ModelHubController(el);
        controller.init();
      },
      destroy() {
        if (controller) {
          controller.destroy();
          controller = null;
        }
      },
    });
  },
});
