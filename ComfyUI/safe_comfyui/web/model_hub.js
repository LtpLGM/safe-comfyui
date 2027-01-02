import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CSS_ID = "safe-comfyui-model-hub-css";
const NODE_REFRESH_DEBOUNCE_MS = 250;
const POLL_INTERVAL_MS = 2500;
const ACTIVE_TASK_STATUSES = new Set([
  "queued",
  "encrypting",
  "downloading",
  "uploading",
  "moving_remote",
  "moving_local",
]);
const SENSITIVE_QUERY_PARAMS = new Set([
  "token",
  "api_key",
  "apikey",
  "access_token",
  "sig",
  "x-amz-signature",
  "x-amz-credential",
  "x-amz-date",
  "x-amz-expires",
  "x-amz-security-token",
]);

// Track completed download/move tasks that have already triggered a ComfyUI node-list refresh.
const refreshedTaskIds = new Set();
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
    if (refreshedTaskIds.has(taskId)) return;
    refreshedTaskIds.add(taskId);
    if (refreshedTaskIds.size > 500) {
      const oldest = refreshedTaskIds.values().next().value;
      if (oldest !== undefined) refreshedTaskIds.delete(oldest);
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

function normalizeUrlForMatch(rawUrl) {
  const input = String(rawUrl || "").trim();
  if (!input) return "";
  try {
    const parsed = new URL(input, window.location?.origin || "http://localhost");
    const kept = [];
    for (const [k, v] of parsed.searchParams.entries()) {
      if (!SENSITIVE_QUERY_PARAMS.has(k.toLowerCase())) {
        kept.push([k, v]);
      }
    }
    parsed.search = "";
    for (const [k, v] of kept) {
      parsed.searchParams.append(k, v);
    }
    return parsed.toString();
  } catch {
    return input.replace(/([?&])(token|api_key|access_token)=[^&#]*/gi, "$1").replace(/[?&]+$/, "");
  }
}

function formatTaskStatusLabel(task) {
  const statusMap = {
    queued: "排队中",
    encrypting: "正在加密为 .senc...",
    downloading: task.chunks > 1 ? `并行下载中 (${task.chunks} 路分片)` : "下载中",
    uploading: "上传中...",
    moving_remote: "正在迁移主仓库目录...",
    moving_local: "正在迁移本地目录...",
    completed: "已完成",
    failed: task.partial
      ? `部分完成（主仓库已迁移，本地失败）: ${task.error || ""}`
      : `失败: ${task.error || ""}`,
    cancelled: "已取消",
  };
  const label = statusMap[task.status] || task.status;
  return `${label}${task.progress ? ` ${task.progress}%` : ""}`;
}

function buildProgressElement(task) {
  const wrap = document.createElement("div");
  wrap.className = "scy-progress-wrap";
  wrap.dataset.taskId = task.task_id;

  const track = document.createElement("div");
  track.className = "scy-progress-track";
  const fill = document.createElement("div");
  const dirClass =
    task.direction === "upload" ? "upload" : task.direction === "move" ? "move" : "";
  fill.className = `scy-progress-fill ${dirClass}`.trim();
  fill.style.width = `${Math.max(2, Math.min(100, task.progress || 0))}%`;
  track.appendChild(fill);
  wrap.appendChild(track);

  const info = document.createElement("div");
  info.className = "scy-progress-text";
  const leftSpan = document.createElement("span");
  leftSpan.className = "scy-progress-left";
  leftSpan.textContent = formatTaskStatusLabel(task);

  const rightParts = [];
  if (task.total_bytes) {
    rightParts.push(`${formatBytes(task.transferred_bytes)} / ${formatBytes(task.total_bytes)}`);
  } else if (task.transferred_bytes) {
    rightParts.push(formatBytes(task.transferred_bytes));
  }
  const spd = formatSpeed(task.speed_bps);
  if (spd) rightParts.push(spd);

  const rightSpan = document.createElement("span");
  rightSpan.className = "scy-progress-right";
  rightSpan.textContent = rightParts.join(" · ");

  info.appendChild(leftSpan);
  info.appendChild(rightSpan);
  wrap.appendChild(info);
  return wrap;
}

function updateProgressElementInPlace(rootEl, task) {
  if (!rootEl || !task || !task.task_id) return;
  const escapedId = typeof CSS !== "undefined" && CSS.escape
    ? CSS.escape(task.task_id)
    : String(task.task_id).replace(/"/g, '\\"');
  const nodes = rootEl.querySelectorAll(`.scy-progress-wrap[data-task-id="${escapedId}"]`);
  if (nodes.length === 0) return;

  const rightParts = [];
  if (task.total_bytes) {
    rightParts.push(`${formatBytes(task.transferred_bytes)} / ${formatBytes(task.total_bytes)}`);
  } else if (task.transferred_bytes) {
    rightParts.push(formatBytes(task.transferred_bytes));
  }
  const spd = formatSpeed(task.speed_bps);
  if (spd) rightParts.push(spd);
  const leftText = formatTaskStatusLabel(task);
  const rightText = rightParts.join(" · ");
  const widthPct = `${Math.max(2, Math.min(100, task.progress || 0))}%`;

  for (const wrap of nodes) {
    const fill = wrap.querySelector(".scy-progress-fill");
    if (fill) {
      fill.style.width = widthPct;
    }
    const leftSpan = wrap.querySelector(".scy-progress-left");
    if (leftSpan) leftSpan.textContent = leftText;
    const rightSpan = wrap.querySelector(".scy-progress-right");
    if (rightSpan) rightSpan.textContent = rightText;
  }
}

function renderDismissibleBanner(container, message, { variant = "error", action = null, onDismiss } = {}) {
  container.innerHTML = "";
  if (!message) {
    container.style.display = "none";
    return;
  }
  container.style.display = "flex";
  container.className = variant === "warn" ? "scy-banner-warn" : "scy-banner-error";

  const body = document.createElement("div");
  body.className = "scy-banner-body";
  const textSpan = document.createElement("span");
  textSpan.textContent = message;
  body.appendChild(textSpan);

  if (action && action.label && typeof action.onClick === "function") {
    const actBtn = document.createElement("button");
    actBtn.type = "button";
    actBtn.className = "scy-btn scy-btn-sm scy-btn-primary";
    actBtn.textContent = action.label;
    actBtn.addEventListener("click", () => action.onClick());
    body.appendChild(actBtn);
  }
  container.appendChild(body);

  if (typeof onDismiss === "function") {
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "scy-banner-close";
    closeBtn.title = "关闭提示";
    closeBtn.setAttribute("aria-label", "关闭提示");
    closeBtn.textContent = "✕";
    closeBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      onDismiss();
    });
    container.appendChild(closeBtn);
  }
}

// Global singleton context-menu popover helper (UI-3: scroll/resize close + toggle debounce)
let activeContextMenu = null;
let activeContextAnchor = null;
let activeContextCleanup = null;
let lastContextClosedAnchor = null;
let lastContextClosedAt = 0;

function closeContextMenu() {
  const closingAnchor = activeContextAnchor;
  if (activeContextMenu) {
    activeContextMenu.remove();
    activeContextMenu = null;
  }
  activeContextAnchor = null;
  if (activeContextCleanup) {
    activeContextCleanup();
    activeContextCleanup = null;
  }
  if (closingAnchor) {
    lastContextClosedAnchor = closingAnchor;
    lastContextClosedAt = Date.now();
  }
}

function openContextMenu(anchorEl, title, items) {
  // Toggle close if clicking the same anchor again (or debounce rapid re-open within 120ms)
  if (activeContextMenu && activeContextAnchor === anchorEl) {
    closeContextMenu();
    return;
  }
  if (
    lastContextClosedAnchor === anchorEl &&
    Date.now() - lastContextClosedAt < 120
  ) {
    return;
  }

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

  const onDocMouseDown = (ev) => {
    if (menu.contains(ev.target)) return;
    if (anchorEl && anchorEl.contains && anchorEl.contains(ev.target)) return;
    closeContextMenu();
  };
  const onKeyDown = (ev) => {
    if (ev.key === "Escape") closeContextMenu();
  };
  const onScrollCapture = (ev) => {
    if (ev.target === menu || (ev.target && menu.contains(ev.target))) return;
    closeContextMenu();
  };
  const onResize = () => {
    closeContextMenu();
  };

  setTimeout(() => {
    document.addEventListener("mousedown", onDocMouseDown);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", onScrollCapture, true);
    window.addEventListener("resize", onResize);
  }, 0);

  activeContextMenu = menu;
  activeContextAnchor = anchorEl;
  activeContextCleanup = () => {
    document.removeEventListener("mousedown", onDocMouseDown);
    document.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("scroll", onScrollCapture, true);
    window.removeEventListener("resize", onResize);
  };
}

/**
 * Shared singleton store managing local/primary model state, transfer polling,
 * global WS progress events, consumer ref-counting, and isolated tab errors.
 */
class HubStore {
  constructor() {
    this.appInstance = null;
    this.activeConsumers = 0;
    this._subscribers = new Set();
    this._pollTimer = null;
    this._wsAttached = false;
    this._hasInitialized = false;
    this._localReqSeq = 0;
    this._transferReqSeq = 0;
    this._localAbortController = null;
    this._transferAbortController = null;

    this.state = {
      loadingLocal: false,
      categories: [],
      availableCategories: [],
      categoryDetails: [],
      counts: { total: 0, local: 0, synced: 0, local_only: 0, remote_only: 0 },
      primaryRepo: {
        configured: false,
        repo: "",
        provider: "auto",
        revision: "",
        synced: false,
        error: null,
      },
      primaryErrorDismissed: false,
      configuredTokens: {},
      concurrency: { max_downloads: 3, chunks_per_file: 6 },
      downloadError: "",
      downloadErrorAction: null,
      managerError: "",
      transfers: [],
    };

    this._wsHandler = (ev) => this._onTransferProgress(ev?.detail);
  }

  setApp(appInstance) {
    this.appInstance = appInstance;
    if (appInstance) {
      nodeRefreshApp = appInstance;
    }
  }

  ensureGlobalWsListener() {
    if (this._wsAttached) return;
    this._wsAttached = true;
    api.addEventListener("safe_comfyui.transfer_progress", this._wsHandler);
  }

  subscribe(fn) {
    this._subscribers.add(fn);
    return () => this._subscribers.delete(fn);
  }

  _emit(event) {
    for (const fn of [...this._subscribers]) {
      try {
        fn(event);
      } catch (err) {
        console.warn("[Safe-ComfyUI] Store subscriber error:", err);
      }
    }
  }

  acquire() {
    this.ensureGlobalWsListener();
    this.activeConsumers += 1;
    if (this.activeConsumers === 1) {
      this._startPolling();
      if (!this._hasInitialized) {
        this._hasInitialized = true;
        void this.loadLocalModels(false);
        void this.loadTransfers();
      } else {
        void this.loadTransfers();
      }
    }
  }

  release() {
    this.activeConsumers = Math.max(0, this.activeConsumers - 1);
    if (this.activeConsumers === 0) {
      this._stopPolling();
      if (this._transferAbortController) {
        this._transferAbortController.abort();
        this._transferAbortController = null;
      }
    }
  }

  _startPolling() {
    if (this._pollTimer) return;
    this._pollTimer = setInterval(() => {
      if (this.activeConsumers <= 0) return;
      const hasActive = this.state.transfers.some((t) => ACTIVE_TASK_STATUSES.has(t.status));
      if (hasActive) {
        void this.loadTransfers();
      }
    }, POLL_INTERVAL_MS);
  }

  _stopPolling() {
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = null;
    }
  }

  clearDownloadError() {
    if (this.state.downloadError || this.state.downloadErrorAction) {
      this.state.downloadError = "";
      this.state.downloadErrorAction = null;
      this._emit({ type: "error_updated", target: "download" });
    }
  }

  setDownloadError(message, action = null) {
    this.state.downloadError = message || "";
    this.state.downloadErrorAction = action;
    this._emit({ type: "error_updated", target: "download" });
  }

  clearManagerError() {
    if (this.state.managerError) {
      this.state.managerError = "";
      this._emit({ type: "error_updated", target: "manager" });
    }
  }

  setManagerError(message) {
    this.state.managerError = message || "";
    this._emit({ type: "error_updated", target: "manager" });
  }

  dismissPrimaryError() {
    this.state.primaryErrorDismissed = true;
    this._emit({ type: "error_updated", target: "primary" });
  }

  _onTransferProgress(task) {
    if (!task || !task.task_id) return;

    // Always trigger ComfyUI node refresh on completed download/move even if sidebar tabs are closed
    const idx = this.state.transfers.findIndex((t) => t.task_id === task.task_id);
    const prevStatus = idx >= 0 ? this.state.transfers[idx].status : null;
    if (idx >= 0) {
      this.state.transfers[idx] = task;
    } else {
      this.state.transfers.unshift(task);
    }

    if (prevStatus !== "completed" && task.status === "completed") {
      if (task.direction === "download" || task.direction === "move") {
        scheduleComfyNodeModelsRefresh(this.appInstance, task.task_id);
      }
      if (this.activeConsumers > 0) {
        void this.loadLocalModels(task.direction === "upload" || task.direction === "move");
      }
      this._emit({ type: "task_transition", task });
      return;
    }

    if (prevStatus !== "failed" && task.status === "failed" && task.direction === "move" && task.partial) {
      this.state.managerError = `主仓库已迁移，本地迁移失败，请刷新后重试${task.error ? `（${task.error}）` : ""}`;
      this._emit({ type: "error_updated", target: "manager" });
      if (this.activeConsumers > 0) {
        void this.loadLocalModels(true, { preserveError: true });
      }
      this._emit({ type: "task_transition", task });
      return;
    }

    if (this.activeConsumers <= 0) return;

    if (prevStatus !== task.status) {
      this._emit({ type: "task_transition", task });
    } else {
      this._emit({ type: "task_progress", task });
    }
  }

  async loadLocalModels(refreshPrimary = false, { preserveError = false } = {}) {
    if (this._localAbortController) {
      this._localAbortController.abort();
    }
    const ac = new AbortController();
    this._localAbortController = ac;
    const seq = ++this._localReqSeq;

    this.state.loadingLocal = true;
    this._emit({ type: "loading_local", loading: true });

    try {
      const query = refreshPrimary ? "?refresh_primary=1" : "";
      const res = await api.fetchApi(`/safe_comfyui/models/local${query}`, {
        signal: ac.signal,
      });
      const data = await res.json();
      if (seq !== this._localReqSeq) return;
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      this.state.categories = data.categories || [];
      this.state.availableCategories = data.available_categories || [];
      this.state.categoryDetails = Array.isArray(data.category_details) && data.category_details.length > 0
        ? data.category_details
        : this.state.categories.map((c) => ({
            name: c.name,
            folders: c.folders || [],
            default_folder: (c.folders && c.folders[0]) || "",
            default_path_index: 0,
            aliases: [],
            display_hint: "",
          }));
      this.state.counts = data.counts || this.state.counts;

      const nextPrimary = data.primary_repo || this.state.primaryRepo;
      if (refreshPrimary || nextPrimary.error !== this.state.primaryRepo.error) {
        this.state.primaryErrorDismissed = false;
      }
      this.state.primaryRepo = nextPrimary;
      this.state.configuredTokens = data.configured_tokens || {};
      this.state.concurrency = data.concurrency || this.state.concurrency;
      if (!preserveError) {
        this.state.managerError = "";
      }
    } catch (err) {
      if (err?.name === "AbortError" || seq !== this._localReqSeq) return;
      this.state.managerError = String(err?.message || err);
    } finally {
      if (seq === this._localReqSeq) {
        this.state.loadingLocal = false;
        this._localAbortController = null;
        this._emit({ type: "models_updated" });
      }
    }
  }

  async loadTransfers() {
    if (this._transferAbortController) {
      this._transferAbortController.abort();
    }
    const ac = new AbortController();
    this._transferAbortController = ac;
    const seq = ++this._transferReqSeq;

    try {
      const res = await api.fetchApi("/safe_comfyui/models/transfers", {
        signal: ac.signal,
      });
      if (!res.ok || seq !== this._transferReqSeq) return;
      const data = await res.json();
      if (seq !== this._transferReqSeq) return;

      const prevActive = new Set(
        this.state.transfers
          .filter((t) => ACTIVE_TASK_STATUSES.has(t.status))
          .map((t) => t.task_id)
      );
      this.state.transfers = data.tasks || [];

      const newlyCompleted = this.state.transfers.filter(
        (t) => prevActive.has(t.task_id) && t.status === "completed"
      );
      const newlyPartialFailed = this.state.transfers.filter(
        (t) => prevActive.has(t.task_id) && t.status === "failed" && t.direction === "move" && t.partial
      );

      if (newlyPartialFailed.length > 0) {
        const first = newlyPartialFailed[0];
        this.state.managerError = `主仓库已迁移，本地迁移失败，请刷新后重试${first.error ? `（${first.error}）` : ""}`;
        this._emit({ type: "error_updated", target: "manager" });
      }

      if (newlyCompleted.length > 0) {
        for (const task of newlyCompleted) {
          if (task.direction === "download" || task.direction === "move") {
            scheduleComfyNodeModelsRefresh(this.appInstance, task.task_id);
          }
        }
        await this.loadLocalModels(true, { preserveError: newlyPartialFailed.length > 0 });
        return;
      }

      if (newlyPartialFailed.length > 0) {
        await this.loadLocalModels(true, { preserveError: true });
        return;
      }

      this._emit({ type: "transfers_updated" });
    } catch (err) {
      if (err?.name === "AbortError") return;
      // ignore transient poll errors
    } finally {
      if (seq === this._transferReqSeq) {
        this._transferAbortController = null;
      }
    }
  }

  async startDownload(fileObj, targetCategory, { overwrite = false, pathIndex = null, token = "" } = {}) {
    this.clearDownloadError();
    try {
      const payload = {
        provider: fileObj.provider || "huggingface",
        download_url: fileObj.download_url,
        target_category: targetCategory,
        relative_subpath: fileObj.relative_subpath || fileObj.relative_path || fileObj.name,
        name: fileObj.name,
        size: fileObj.size,
        overwrite: Boolean(overwrite),
        token: token ? token.trim() : undefined,
      };
      if (typeof pathIndex === "number" && pathIndex >= 0) {
        payload.path_index = pathIndex;
      }

      const res = await api.fetchApi("/safe_comfyui/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = data.error || `HTTP ${res.status}`;
        if (res.status === 409 && !overwrite && /存在|覆盖/.test(msg)) {
          this.setDownloadError(`下载冲突: ${msg}`, {
            label: "覆盖下载",
            onClick: () =>
              this.startDownload(fileObj, targetCategory, { overwrite: true, pathIndex, token }),
          });
          return null;
        }
        throw new Error(msg);
      }
      if (data.task) {
        this._onTransferProgress(data.task);
      }
      return data.task || null;
    } catch (err) {
      this.setDownloadError(`下载启动失败: ${err?.message || err}`);
      return null;
    }
  }

  async startUpload(modelObj, uploadMode) {
    this.clearManagerError();
    try {
      const payload = {
        category: modelObj.category,
        relative_path: modelObj.relative_path,
        upload_mode: uploadMode,
      };
      if (typeof modelObj.path_index === "number" && modelObj.path_index >= 0) {
        payload.path_index = modelObj.path_index;
      }

      const res = await api.fetchApi("/safe_comfyui/models/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      if (data.task) {
        this._onTransferProgress(data.task);
      }
      return data.task || null;
    } catch (err) {
      this.setManagerError(`上传启动失败: ${err?.message || err}`);
      return null;
    }
  }

  async startMove(movePayload, { signal } = {}) {
    this.clearManagerError();
    const res = await api.fetchApi("/safe_comfyui/models/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(movePayload),
      signal,
    });
    const data = await res.json();
    if (!res.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    if (res.status === 200 || data.mode === "sync") {
      scheduleComfyNodeModelsRefresh(this.appInstance);
      await this.loadLocalModels(false);
    } else if (data.task) {
      this._onTransferProgress(data.task);
    }
    return { status: res.status, data };
  }

  async cancelTransfer(taskId) {
    try {
      const res = await api.fetchApi(
        `/safe_comfyui/models/transfers/${encodeURIComponent(taskId)}/cancel`,
        { method: "POST" }
      );
      const data = await res.json();
      if (res.ok && data.task) {
        this._onTransferProgress(data.task);
      }
    } catch {
      // ignore
    }
  }

  /**
   * UI-7: Check if a remote file already exists on local disk.
   * Strictly ignores `remote_only` entries in merged categories.
   */
  hasLocalModel(fileObj, isScyModelsMode = false) {
    if (!fileObj) return false;
    const sub = String(fileObj.relative_subpath || fileObj.relative_path || fileObj.name || "")
      .replace(/\\/g, "/")
      .replace(/^\/+/, "")
      .toLowerCase();
    const fname = String(fileObj.name || "").toLowerCase();
    const targetCat = isScyModelsMode ? (fileObj.category || "") : "";

    for (const cat of this.state.categories) {
      if (targetCat && cat.name !== targetCat) continue;
      for (const m of cat.models || []) {
        if (m.sync_status === "remote_only") continue;
        const mRel = String(m.relative_path || "").replace(/\\/g, "/").toLowerCase();
        const mName = String(m.name || "").toLowerCase();
        if (sub && mRel === sub) return true;
        if (fname && mName === fname) return true;
      }
    }
    return false;
  }

  /**
   * FN-1: Match active transfer tasks accurately.
   * For remote download files, prefer matching source_url/download_url + relative_subpath.
   */
  findActiveTaskFor(direction, { category = null, relativePath = "", name = "", downloadUrl = "" } = {}) {
    const cleanRel = String(relativePath || name || "").replace(/\\/g, "/").replace(/^\/+/, "");
    const normUrl = downloadUrl ? normalizeUrlForMatch(downloadUrl) : "";

    return this.state.transfers.find((t) => {
      if (!ACTIVE_TASK_STATUSES.has(t.status)) return false;
      if (direction !== "any" && t.direction !== direction) return false;

      if (t.direction === "download" && normUrl) {
        const taskUrl = normalizeUrlForMatch(t.source_url || t.download_url || "");
        if (taskUrl) {
          const sameUrl = taskUrl === normUrl;
          const sameSub =
            (cleanRel && t.relative_path === cleanRel) || (name && t.name === name);
          const sameCat = !category || t.category === category;
          if (sameUrl && sameSub && sameCat) return true;
          // If taskUrl is known and differs, do not cross-bind different URLs with same filename
          return false;
        }
      }

      if (t.direction === "move") {
        if (!category) return false;
        const matchSrc = t.category === category && t.relative_path === cleanRel;
        const dstRel = t.dst_relative_path || t.relative_path;
        const matchDst = t.dst_category === category && dstRel === cleanRel;
        return matchSrc || matchDst;
      }

      if (category) {
        return t.category === category && t.relative_path === cleanRel;
      }
      return t.relative_path === cleanRel && (!name || t.name === name);
    });
  }

  getCategoryMeta(catName) {
    const found = this.state.categoryDetails.find((c) => c.name === catName);
    if (found) return found;
    const cat = this.state.categories.find((c) => c.name === catName);
    return {
      name: catName,
      folders: cat?.folders || [],
      default_folder: (cat?.folders && cat.folders[0]) || "",
      default_path_index: 0,
      aliases: [],
      display_hint: "",
    };
  }
}

const hubStore = new HubStore();

/**
 * Reusable collapsible, bounded-height transfer bar widget with in-place progress updates.
 */
class TransferBarWidget {
  constructor(store) {
    this.store = store;
    this.expanded = false;
    this._renderedSignature = "";

    this.root = document.createElement("div");
    this.root.className = "scy-transfers-bar";
    this.root.style.display = "none";

    this.headerEl = document.createElement("div");
    this.headerEl.className = "scy-transfers-header";
    this.summaryEl = document.createElement("span");
    this.toggleLabelEl = document.createElement("span");
    this.headerEl.appendChild(this.summaryEl);
    this.headerEl.appendChild(this.toggleLabelEl);
    this.headerEl.addEventListener("click", () => {
      this.expanded = !this.expanded;
      this.sync(true);
    });

    this.listEl = document.createElement("div");
    this.listEl.className = "scy-transfers-list";
    this.listEl.style.display = "none";

    this.root.appendChild(this.headerEl);
    this.root.appendChild(this.listEl);
  }

  sync(forceListRebuild = false) {
    const { transfers, concurrency } = this.store.state;
    if (!transfers || transfers.length === 0) {
      this.root.style.display = "none";
      this._renderedSignature = "";
      return;
    }
    this.root.style.display = "block";

    const activeCount = transfers.filter((t) => ACTIVE_TASK_STATUSES.has(t.status)).length;
    this.summaryEl.innerHTML = `<i class="mdi mdi-swap-vertical"></i> 传输队列：进行中 <b>${activeCount}</b> / 历史 ${transfers.length}（并行 ${concurrency.max_downloads} 文件 · ${concurrency.chunks_per_file} 路分片）`;
    this.toggleLabelEl.textContent = this.expanded ? "收起 ▴" : "展开 ▾";

    if (!this.expanded) {
      this.listEl.style.display = "none";
      return;
    }
    this.listEl.style.display = "flex";

    const visible = transfers.slice(0, 20);
    const sig = visible.map((t) => `${t.task_id}:${t.status}:${t.direction}:${t.dst_category || ""}`).join("|");
    if (!forceListRebuild && sig === this._renderedSignature) {
      return;
    }
    this._renderedSignature = sig;

    const prevScroll = this.listEl.scrollTop;
    this.listEl.innerHTML = "";
    for (const t of visible) {
      const item = document.createElement("div");
      item.className = "scy-transfer-item";

      const top = document.createElement("div");
      top.className = "scy-transfer-top";
      const nameEl = document.createElement("span");
      nameEl.className = "scy-model-name";
      const arrow = t.direction === "upload" ? "↑" : t.direction === "move" ? "⇄" : "↓";
      const catTag =
        t.direction === "move" && t.dst_category
          ? `[${t.category} → ${t.dst_category}]`
          : `[${t.category}]`;
      nameEl.textContent = `${arrow} ${catTag} ${t.name}`;
      nameEl.title = `${catTag} ${t.relative_path || t.name}`;
      top.appendChild(nameEl);

      if (ACTIVE_TASK_STATUSES.has(t.status)) {
        const cbtn = document.createElement("button");
        cbtn.type = "button";
        cbtn.className = "scy-btn scy-btn-sm scy-btn-danger";
        cbtn.textContent = "取消";
        cbtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          void this.store.cancelTransfer(t.task_id);
        });
        top.appendChild(cbtn);
      }
      item.appendChild(top);
      item.appendChild(buildProgressElement(t));
      this.listEl.appendChild(item);
    }
    this.listEl.scrollTop = prevScroll;
  }

  updateProgress(task) {
    const activeCount = this.store.state.transfers.filter((t) =>
      ACTIVE_TASK_STATUSES.has(t.status)
    ).length;
    const { transfers, concurrency } = this.store.state;
    this.summaryEl.innerHTML = `<i class="mdi mdi-swap-vertical"></i> 传输队列：进行中 <b>${activeCount}</b> / 历史 ${transfers.length}（并行 ${concurrency.max_downloads} 文件 · ${concurrency.chunks_per_file} 路分片）`;
    if (this.expanded) {
      updateProgressElementInPlace(this.listEl, task);
    }
  }
}

/**
 * Tab 1: Model Download ("模型下载")
 * Handles multi-provider / Civitai repo inspection and downloading to local categories.
 */
class ModelDownloadTabController {
  constructor(rootEl, store) {
    this.rootEl = rootEl;
    this.store = store;
    this._destroyed = false;
    this._abortControllers = new Set();
    this._inspectSeq = 0;

    this.state = {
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
      collapsedInspectCats: new Set(),
    };

    this._transferWidget = new TransferBarWidget(this.store);
    this._unsubscribe = null;
  }

  init() {
    if (this._destroyed) return;
    this._mountSkeleton();
    this._unsubscribe = this.store.subscribe((ev) => this._onStoreEvent(ev));
    this.store.acquire();
    this._syncAllDynamicRegions();
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    closeContextMenu();
    for (const ac of this._abortControllers) {
      ac.abort();
    }
    this._abortControllers.clear();
    if (this._unsubscribe) {
      this._unsubscribe();
      this._unsubscribe = null;
    }
    this.store.release();
  }

  _newAbortController() {
    const ac = new AbortController();
    this._abortControllers.add(ac);
    return ac;
  }

  _releaseAbortController(ac) {
    this._abortControllers.delete(ac);
  }

  _looksLikeCivitaiInput() {
    if (this.state.pullProvider === "civitai") return true;
    return /civitai\.(com|red)/i.test(this.state.pullRepo);
  }

  _clearInspectError() {
    if (this.state.inspectError) {
      this.state.inspectError = "";
      this._syncInspectError();
    }
  }

  _mountSkeleton() {
    const root = this.rootEl;
    if (!root) return;
    root.innerHTML = "";

    const container = document.createElement("div");
    container.className = "scy-hub";

    // 1. Header
    const header = document.createElement("div");
    header.className = "scy-header";
    header.innerHTML = `
      <div class="scy-title">
        <i class="mdi mdi-cloud-download-outline"></i>
        <span>模型下载</span>
      </div>
    `;
    const headerActions = document.createElement("div");
    headerActions.className = "scy-header-actions";
    this._refreshBtn = document.createElement("button");
    this._refreshBtn.type = "button";
    this._refreshBtn.className = "scy-btn scy-btn-sm";
    this._refreshBtn.title = "刷新本地目录分类与已有模型索引";
    this._refreshBtn.innerHTML = `<i class="mdi mdi-refresh"></i><span>刷新目录</span>`;
    this._refreshBtn.addEventListener("click", () => {
      void this.store.loadLocalModels(false);
    });
    headerActions.appendChild(this._refreshBtn);
    header.appendChild(headerActions);
    container.appendChild(header);

    // 2. Dismissible downloadError Banner
    this._downloadErrorEl = document.createElement("div");
    this._downloadErrorEl.style.display = "none";
    container.appendChild(this._downloadErrorEl);

    // 3. Collapsible Bounded Transfer Bar
    container.appendChild(this._transferWidget.root);

    // 4. Fixed Pull Form (never destroyed on updates)
    const panel = document.createElement("div");
    panel.className = "scy-pull-panel";

    // Row 1: Provider + Repo Input
    const row1 = document.createElement("div");
    row1.className = "scy-form-row";

    this._provSelect = document.createElement("select");
    this._provSelect.className = "scy-select";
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
      this._provSelect.appendChild(o);
    }
    this._provSelect.value = this.state.pullProvider;
    this._provSelect.addEventListener("change", (ev) => {
      this.state.pullProvider = ev.target.value;
      this._clearInspectError();
      this._syncPullModeControls();
    });

    this._repoInput = document.createElement("input");
    this._repoInput.type = "text";
    this._repoInput.className = "scy-input";
    this._repoInput.placeholder = "owner/repo、HF/ModelScope/GitHub/Git 或 Civitai 网址";
    this._repoInput.value = this.state.pullRepo;
    this._repoInput.addEventListener("input", (ev) => {
      this.state.pullRepo = ev.target.value;
      this._clearInspectError();
      this._syncPullModeControls();
    });
    this._repoInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        void this.inspectRepo();
      }
    });

    row1.appendChild(this._provSelect);
    row1.appendChild(this._repoInput);
    panel.appendChild(row1);

    // Row 2: Mode selector / Civitai hint
    this._modeRowEl = document.createElement("div");
    this._modeRowEl.className = "scy-mode-group";

    this._mode1Btn = document.createElement("button");
    this._mode1Btn.type = "button";
    this._mode1Btn.className = "scy-mode-btn";
    this._mode1Btn.textContent = "模式1：遍历权重扩展名";
    this._mode1Btn.title = "遍历 .safetensors / .gguf / .ckpt / .senc";
    this._mode1Btn.addEventListener("click", () => {
      this.state.pullMode = "extensions";
      this._clearInspectError();
      this._syncPullModeControls();
    });

    this._mode2Btn = document.createElement("button");
    this._mode2Btn.type = "button";
    this._mode2Btn.className = "scy-mode-btn";
    this._mode2Btn.textContent = "模式2：读取 scy_models 目录";
    this._mode2Btn.title = "读取仓库 scy_models/ 下按 ComfyUI 分类组织的权重";
    this._mode2Btn.addEventListener("click", () => {
      this.state.pullMode = "scy_models";
      this._clearInspectError();
      this._syncPullModeControls();
    });

    this._modeRowEl.appendChild(this._mode1Btn);
    this._modeRowEl.appendChild(this._mode2Btn);
    panel.appendChild(this._modeRowEl);

    this._civitaiHintEl = document.createElement("div");
    this._civitaiHintEl.className = "scy-hint";
    this._civitaiHintEl.textContent =
      "已识别 Civitai 链接：将自动检测 Model 主页（列出全部权重）或具体权重/版本链接。";
    this._civitaiHintEl.style.display = "none";
    panel.appendChild(this._civitaiHintEl);

    // Row 3: Advanced toggle + Read button
    const row3 = document.createElement("div");
    row3.className = "scy-form-row";
    row3.style.justifyContent = "space-between";

    this._advToggleEl = document.createElement("span");
    this._advToggleEl.className = "scy-advanced-toggle";
    this._advToggleEl.addEventListener("click", () => {
      this.state.showAdvanced = !this.state.showAdvanced;
      this._syncAdvancedBox();
    });

    this._readBtn = document.createElement("button");
    this._readBtn.type = "button";
    this._readBtn.className = "scy-btn scy-btn-primary";
    this._readBtn.addEventListener("click", () => {
      void this.inspectRepo();
    });

    row3.appendChild(this._advToggleEl);
    row3.appendChild(this._readBtn);
    panel.appendChild(row3);

    // Advanced Box
    this._advBoxEl = document.createElement("div");
    this._advBoxEl.className = "scy-advanced-box";
    this._advBoxEl.style.display = "none";

    this._revInput = document.createElement("input");
    this._revInput.type = "text";
    this._revInput.className = "scy-input";
    this._revInput.placeholder = "可选分支 / Revision（如 main / master）";
    this._revInput.addEventListener("input", (ev) => {
      this.state.pullRevision = ev.target.value;
      this._clearInspectError();
    });

    this._epInput = document.createElement("input");
    this._epInput.type = "text";
    this._epInput.className = "scy-input";
    this._epInput.placeholder = "可选 HF 自定义镜像 Endpoint（如 https://hf-mirror.com）";
    this._epInput.addEventListener("input", (ev) => {
      this.state.pullEndpoint = ev.target.value;
      this._clearInspectError();
    });

    this._tokInput = document.createElement("input");
    this._tokInput.type = "password";
    this._tokInput.className = "scy-input";
    this._tokInput.placeholder = "可选临时 Access Token（启动参数已配置时可留空）";
    this._tokInput.addEventListener("input", (ev) => {
      this.state.pullToken = ev.target.value;
    });

    this._tokensHintEl = document.createElement("div");
    this._tokensHintEl.className = "scy-hint";
    this._tokensHintEl.style.display = "none";

    this._advBoxEl.appendChild(this._revInput);
    this._advBoxEl.appendChild(this._epInput);
    this._advBoxEl.appendChild(this._tokInput);
    this._advBoxEl.appendChild(this._tokensHintEl);
    panel.appendChild(this._advBoxEl);

    // Inspect Error Banner
    this._inspectErrorEl = document.createElement("div");
    this._inspectErrorEl.style.display = "none";
    this._inspectErrorEl.style.margin = "0";
    panel.appendChild(this._inspectErrorEl);

    container.appendChild(panel);

    // 5. Scrollable Results Area
    this._scrollEl = document.createElement("div");
    this._scrollEl.className = "scy-scroll";
    this._resultsEl = document.createElement("div");
    this._scrollEl.appendChild(this._resultsEl);
    container.appendChild(this._scrollEl);

    root.appendChild(container);
  }

  _syncAllDynamicRegions() {
    if (this._destroyed) return;
    this._syncHeaderState();
    this._syncDownloadError();
    this._syncPullModeControls();
    this._syncAdvancedBox();
    this._syncTokensHint();
    this._syncInspectButton();
    this._syncInspectError();
    this._transferWidget.sync();
    this._renderInspectResults();
  }

  _syncHeaderState() {
    if (this._refreshBtn) {
      this._refreshBtn.disabled = Boolean(this.store.state.loadingLocal);
    }
  }

  _syncDownloadError() {
    if (!this._downloadErrorEl) return;
    renderDismissibleBanner(this._downloadErrorEl, this.store.state.downloadError, {
      action: this.store.state.downloadErrorAction,
      onDismiss: () => this.store.clearDownloadError(),
    });
  }

  _syncPullModeControls() {
    if (!this._modeRowEl) return;
    const isCivitai = this._looksLikeCivitaiInput();
    this._modeRowEl.style.display = isCivitai ? "none" : "flex";
    this._civitaiHintEl.style.display = isCivitai ? "block" : "none";
    this._mode1Btn.className = `scy-mode-btn ${this.state.pullMode === "extensions" ? "active" : ""}`;
    this._mode2Btn.className = `scy-mode-btn ${this.state.pullMode === "scy_models" ? "active" : ""}`;
  }

  _syncAdvancedBox() {
    if (!this._advToggleEl || !this._advBoxEl) return;
    this._advToggleEl.textContent = this.state.showAdvanced
      ? "高级选项（分支/镜像/Token）▴"
      : "高级选项（分支/镜像/Token）▾";
    this._advBoxEl.style.display = this.state.showAdvanced ? "flex" : "none";
  }

  _syncTokensHint() {
    if (!this._tokensHintEl) return;
    const configuredList = Object.entries(this.store.state.configuredTokens || {})
      .filter(([, ok]) => ok)
      .map(([k]) => k);
    if (configuredList.length > 0) {
      this._tokensHintEl.style.display = "block";
      this._tokensHintEl.textContent = `启动参数已配置默认 Token：${configuredList.join("、")}`;
    } else {
      this._tokensHintEl.style.display = "none";
    }
  }

  _syncInspectButton() {
    if (!this._readBtn) return;
    this._readBtn.disabled = this.state.inspecting;
    this._readBtn.innerHTML = this.state.inspecting
      ? `<i class="mdi mdi-loading mdi-spin"></i><span>读取中...</span>`
      : `<i class="mdi mdi-magnify"></i><span>读取权重列表</span>`;
  }

  _syncInspectError() {
    if (!this._inspectErrorEl) return;
    renderDismissibleBanner(this._inspectErrorEl, this.state.inspectError, {
      onDismiss: () => this._clearInspectError(),
    });
    if (this.state.inspectError) {
      this._inspectErrorEl.style.margin = "0";
    }
  }

  _onStoreEvent(ev) {
    if (this._destroyed || !ev) return;
    switch (ev.type) {
      case "loading_local":
        this._syncHeaderState();
        break;
      case "models_updated":
        this._syncHeaderState();
        this._syncTokensHint();
        this._syncDownloadError();
        this._renderInspectResults();
        break;
      case "error_updated":
        if (ev.target === "download") {
          this._syncDownloadError();
        }
        break;
      case "transfers_updated":
        this._transferWidget.sync();
        this._renderInspectResults();
        break;
      case "task_transition":
        this._transferWidget.sync(true);
        this._renderInspectResults();
        break;
      case "task_progress":
        this._transferWidget.updateProgress(ev.task);
        updateProgressElementInPlace(this._resultsEl, ev.task);
        break;
      default:
        break;
    }
  }

  async inspectRepo() {
    if (this._destroyed) return;
    const repo = this.state.pullRepo.trim();
    if (!repo) {
      this.state.inspectError = "请输入仓库地址（如 owner/repo 或完整 URL）或 Civitai 链接";
      this._syncInspectError();
      return;
    }

    const seq = ++this._inspectSeq;
    const ac = this._newAbortController();
    this.state.inspecting = true;
    this.state.inspectError = "";
    this.state.inspectResult = null;
    this.state.collapsedInspectCats.clear();
    this._syncInspectButton();
    this._syncInspectError();
    this._renderInspectResults();

    try {
      const res = await api.fetchApi("/safe_comfyui/models/repo/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ac.signal,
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
      if (this._destroyed || seq !== this._inspectSeq) return;
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.state.inspectResult = data;
    } catch (err) {
      if (err?.name === "AbortError" || this._destroyed || seq !== this._inspectSeq) return;
      this.state.inspectError = String(err?.message || err);
    } finally {
      this._releaseAbortController(ac);
      if (!this._destroyed && seq === this._inspectSeq) {
        this.state.inspecting = false;
        this._syncInspectButton();
        this._syncInspectError();
        this._renderInspectResults();
      }
    }
  }

  openCategoryPicker(anchorEl, fileObj) {
    const rec = fileObj.recommended_category || "checkpoints";
    const cats = [...(this.store.state.availableCategories || [])];
    if (cats.length === 0) {
      cats.push(
        "checkpoints",
        "loras",
        "controlnet",
        "vae",
        "diffusion_models",
        "text_encoders",
        "clip_vision",
        "upscale_models",
        "embeddings",
        "LLM"
      );
    }
    if (!cats.includes(rec)) cats.unshift(rec);
    cats.sort((a, b) => (a === rec ? -1 : b === rec ? 1 : 0));

    openContextMenu(
      anchorEl,
      "选择下载到的本地目录",
      cats.map((cat) => {
        const meta = this.store.getCategoryMeta(cat);
        const hint = meta.display_hint ? ` (${meta.display_hint})` : "";
        return {
          label: `${cat}${hint}`,
          badge: cat === rec ? "推荐" : null,
          onSelect: () => {
            void this.store.startDownload(fileObj, cat, {
              token: this.state.pullToken,
            });
          },
        };
      })
    );
  }

  _renderInspectResults() {
    if (!this._resultsEl || this._destroyed) return;
    const prevScroll = this._scrollEl ? this._scrollEl.scrollTop : 0;
    this._resultsEl.innerHTML = "";

    const res = this.state.inspectResult;
    if (!res) {
      if (!this.state.inspecting) {
        const empty = document.createElement("div");
        empty.className = "scy-empty";
        empty.textContent =
          "输入 HuggingFace / ModelScope / GitHub / Git 仓库或 Civitai 链接并点击「读取权重列表」，即可预览并下载模型到指定目录。";
        this._resultsEl.appendChild(empty);
      }
      return;
    }

    const section = document.createElement("div");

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

    const titleSpan = document.createElement("span");
    titleSpan.textContent = `${res.model_name || res.repo_id} · ${modeLabel} (${(res.files || []).length})`;
    header.appendChild(titleSpan);

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "scy-btn scy-btn-sm";
    clearBtn.textContent = "清空结果";
    clearBtn.addEventListener("click", () => {
      this.state.inspectResult = null;
      this.state.collapsedInspectCats.clear();
      this._renderInspectResults();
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
      wdiv.className = "scy-banner-warn";
      wdiv.style.margin = "0 0 6px 0";
      wdiv.textContent = warn;
      section.appendChild(wdiv);
    }

    if (!res.files || res.files.length === 0) {
      const empty = document.createElement("div");
      empty.className = "scy-empty";
      empty.textContent = "未找到符合条件的权重文件。";
      section.appendChild(empty);
      this._resultsEl.appendChild(section);
      return;
    }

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
        const isCollapsed = this.state.collapsedInspectCats.has(cat);

        const ch = document.createElement("div");
        ch.className = "scy-cat-header";
        const meta = this.store.getCategoryMeta(cat);
        const hintHtml = meta.display_hint
          ? `<span class="scy-cat-hint">(${escapeHtml(meta.display_hint)})</span>`
          : "";
        ch.innerHTML = `
          <span class="scy-cat-label">
            <i class="mdi ${isCollapsed ? "mdi-chevron-right" : "mdi-chevron-down"}"></i>
            <i class="mdi mdi-folder-outline"></i>
            <span>${escapeHtml(cat)}</span>
            ${hintHtml}
          </span>
          <span class="scy-cat-count">${files.length}</span>
        `;
        ch.addEventListener("click", () => {
          if (this.state.collapsedInspectCats.has(cat)) {
            this.state.collapsedInspectCats.delete(cat);
          } else {
            this.state.collapsedInspectCats.add(cat);
          }
          this._renderInspectResults();
        });
        box.appendChild(ch);

        if (!isCollapsed) {
          const list = document.createElement("div");
          list.className = "scy-model-list";
          for (const f of files) {
            list.appendChild(this._renderRemoteFileRow(f, true));
          }
          box.appendChild(list);
        }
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

    this._resultsEl.appendChild(section);
    if (this._scrollEl) {
      this._scrollEl.scrollTop = prevScroll;
    }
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
    nameEl.title = fileObj.path || fileObj.name;
    nameWrap.appendChild(nameEl);

    const actionWrap = document.createElement("div");
    actionWrap.className = "scy-model-action";

    const activeTask = this.store.findActiveTaskFor("download", {
      category: isScyModelsMode ? fileObj.category : null,
      relativePath: fileObj.relative_subpath || fileObj.relative_path || fileObj.name,
      name: fileObj.name,
      downloadUrl: fileObj.download_url,
    });

    if (activeTask) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "scy-btn scy-btn-sm scy-btn-danger";
      cancelBtn.textContent = "取消";
      cancelBtn.addEventListener("click", () => {
        void this.store.cancelTransfer(activeTask.task_id);
      });
      actionWrap.appendChild(cancelBtn);
    } else {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "scy-btn scy-btn-sm scy-btn-download";
      if (isScyModelsMode) {
        dlBtn.innerHTML = `<i class="mdi mdi-download"></i><span>下载</span>`;
        dlBtn.title = `下载到 ${fileObj.category}（右键可改选目录）`;
        dlBtn.addEventListener("click", () => {
          void this.store.startDownload(fileObj, fileObj.category, {
            token: this.state.pullToken,
          });
        });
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
    if (this.store.hasLocalModel(fileObj, isScyModelsMode)) {
      badges.push(`<span class="scy-badge scy-badge-local-exists">本地已存在</span>`);
    }
    badges.push(`<span>${escapeHtml(formatBytes(fileObj.size))}</span>`);
    if (fileObj.path && fileObj.path !== fileObj.name) {
      badges.push(`<span title="${escapeHtml(fileObj.path)}">${escapeHtml(fileObj.path)}</span>`);
    }
    meta.innerHTML = badges.join("");
    row.appendChild(meta);

    if (activeTask) {
      row.appendChild(buildProgressElement(activeTask));
    }

    return row;
  }
}

/**
 * Tab 2: Repository Manager ("仓库管理")
 * Handles local model scanning, primary repo 3-way sync, upload, and directory moves.
 */
class RepoManagerTabController {
  constructor(rootEl, store) {
    this.rootEl = rootEl;
    this.store = store;
    this._destroyed = false;
    this._abortControllers = new Set();
    this._isComposing = false;
    this._activeModalCleanup = null;

    this.state = {
      collapsedCats: new Set(),
      searchText: "",
      extFilter: "all",
      syncFilter: "all",
    };

    this._transferWidget = new TransferBarWidget(this.store);
    this._unsubscribe = null;
  }

  init() {
    if (this._destroyed) return;
    this._mountSkeleton();
    this._unsubscribe = this.store.subscribe((ev) => this._onStoreEvent(ev));
    this.store.acquire();
    this._syncAllDynamicRegions();
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    closeContextMenu();
    this._closeMoveModal();
    for (const ac of this._abortControllers) {
      ac.abort();
    }
    this._abortControllers.clear();
    if (this._unsubscribe) {
      this._unsubscribe();
      this._unsubscribe = null;
    }
    this.store.release();
  }

  _newAbortController() {
    const ac = new AbortController();
    this._abortControllers.add(ac);
    return ac;
  }

  _releaseAbortController(ac) {
    this._abortControllers.delete(ac);
  }

  _mountSkeleton() {
    const root = this.rootEl;
    if (!root) return;
    root.innerHTML = "";

    const container = document.createElement("div");
    container.className = "scy-hub";

    // 1. Header
    const header = document.createElement("div");
    header.className = "scy-header";
    header.innerHTML = `
      <div class="scy-title">
        <i class="mdi mdi-source-repository"></i>
        <span>仓库管理</span>
      </div>
    `;
    const headerActions = document.createElement("div");
    headerActions.className = "scy-header-actions";

    this._refreshBtn = document.createElement("button");
    this._refreshBtn.type = "button";
    this._refreshBtn.className = "scy-btn scy-btn-sm";
    this._refreshBtn.title = "刷新本地模型与主远程仓库状态";
    this._refreshBtn.innerHTML = `<i class="mdi mdi-refresh"></i><span>刷新同步</span>`;
    this._refreshBtn.addEventListener("click", () => {
      void this.store.loadLocalModels(true);
    });
    headerActions.appendChild(this._refreshBtn);
    header.appendChild(headerActions);
    container.appendChild(header);

    // 2. Primary Repo Read-Only Status Bar + Error
    this._primaryBarEl = document.createElement("div");
    this._primaryBarEl.className = "scy-primary-bar";
    this._primaryBarEl.style.display = "none";
    container.appendChild(this._primaryBarEl);

    this._primaryErrorEl = document.createElement("div");
    this._primaryErrorEl.style.display = "none";
    container.appendChild(this._primaryErrorEl);

    // 3. Dismissible managerError Banner
    this._managerErrorEl = document.createElement("div");
    this._managerErrorEl.style.display = "none";
    container.appendChild(this._managerErrorEl);

    // 4. Collapsible Bounded Transfer Bar
    container.appendChild(this._transferWidget.root);

    // 5. Fixed Filter Toolbar (never recreated, preserves search input focus & IME!)
    const filters = document.createElement("div");
    filters.className = "scy-filters";

    this._searchInput = document.createElement("input");
    this._searchInput.type = "text";
    this._searchInput.className = "scy-input";
    this._searchInput.placeholder = "搜索本地/主仓库模型名称或分类...";
    this._searchInput.value = this.state.searchText;
    this._searchInput.addEventListener("compositionstart", () => {
      this._isComposing = true;
    });
    this._searchInput.addEventListener("compositionend", (ev) => {
      this._isComposing = false;
      this.state.searchText = ev.target.value;
      this._renderModelsList();
    });
    this._searchInput.addEventListener("input", (ev) => {
      this.state.searchText = ev.target.value;
      if (!this._isComposing) {
        this._renderModelsList();
      }
    });
    filters.appendChild(this._searchInput);

    // Format chips
    this._extChipButtons = new Map();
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
      chip.className = "scy-chip";
      chip.textContent = opt.label;
      chip.addEventListener("click", () => {
        this.state.extFilter = opt.key;
        this._syncFilterChips();
        this._renderModelsList();
      });
      this._extChipButtons.set(opt.key, chip);
      extChips.appendChild(chip);
    }
    filters.appendChild(extChips);

    // Sync status chips
    this._syncChipButtons = new Map();
    this._syncChipsEl = document.createElement("div");
    this._syncChipsEl.className = "scy-chip-row";
    this._syncChipsEl.style.display = "none";
    for (const opt of [
      { key: "all", label: "全部状态" },
      { key: "remote_only", label: "仅远端 (灰)" },
      { key: "local_only", label: "仅本地 (橘)" },
      { key: "synced", label: "已同步" },
    ]) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "scy-chip";
      chip.textContent = opt.label;
      chip.addEventListener("click", () => {
        this.state.syncFilter = opt.key;
        this._syncFilterChips();
        this._renderModelsList();
      });
      this._syncChipButtons.set(opt.key, chip);
      this._syncChipsEl.appendChild(chip);
    }
    filters.appendChild(this._syncChipsEl);
    container.appendChild(filters);

    // 6. Scrollable Models List
    this._scrollEl = document.createElement("div");
    this._scrollEl.className = "scy-scroll";
    this._listEl = document.createElement("div");
    this._scrollEl.appendChild(this._listEl);
    container.appendChild(this._scrollEl);

    root.appendChild(container);
  }

  _syncAllDynamicRegions() {
    if (this._destroyed) return;
    this._syncHeaderState();
    this._syncPrimaryRepoBar();
    this._syncManagerError();
    this._syncFilterChips();
    this._transferWidget.sync();
    this._renderModelsList();
  }

  _syncHeaderState() {
    if (this._refreshBtn) {
      this._refreshBtn.disabled = Boolean(this.store.state.loadingLocal);
    }
  }

  _syncPrimaryRepoBar() {
    const { primaryRepo, counts, primaryErrorDismissed } = this.store.state;
    if (primaryRepo.configured) {
      this._primaryBarEl.style.display = "flex";
      this._primaryBarEl.innerHTML = `
        <div class="scy-primary-top">
          <span class="scy-primary-repo-name" title="${escapeHtml(primaryRepo.repo)}">
            <i class="mdi mdi-source-repository"></i> 主仓库: ${escapeHtml(primaryRepo.repo)}
          </span>
          <span class="scy-badge">${escapeHtml(primaryRepo.provider || "auto")}</span>
        </div>
        <div class="scy-legend">
          <span><i class="scy-legend-dot scy-dot-synced"></i>已同步 (${counts.synced || 0})</span>
          <span><i class="scy-legend-dot scy-dot-remote"></i>仅远端 (${counts.remote_only || 0})</span>
          <span><i class="scy-legend-dot scy-dot-local"></i>仅本地 (${counts.local_only || 0})</span>
        </div>
      `;
      if (primaryRepo.error && !primaryErrorDismissed) {
        renderDismissibleBanner(
          this._primaryErrorEl,
          `主远程仓库同步失败: ${primaryRepo.error}`,
          { onDismiss: () => this.store.dismissPrimaryError() }
        );
      } else {
        renderDismissibleBanner(this._primaryErrorEl, "");
      }
    } else {
      this._primaryBarEl.style.display = "none";
      renderDismissibleBanner(this._primaryErrorEl, "");
    }
  }

  _syncManagerError() {
    if (!this._managerErrorEl) return;
    renderDismissibleBanner(this._managerErrorEl, this.store.state.managerError, {
      onDismiss: () => this.store.clearManagerError(),
    });
  }

  _syncFilterChips() {
    const { primaryRepo } = this.store.state;
    const syncAvailable = Boolean(primaryRepo.configured && primaryRepo.synced);
    // UI-5: Auto-reset syncFilter to "all" when primary repo is not synced
    if (!syncAvailable && this.state.syncFilter !== "all") {
      this.state.syncFilter = "all";
    }

    for (const [key, btn] of this._extChipButtons.entries()) {
      btn.className = `scy-chip ${this.state.extFilter === key ? "active" : ""}`;
    }

    this._syncChipsEl.style.display = syncAvailable ? "flex" : "none";
    for (const [key, btn] of this._syncChipButtons.entries()) {
      btn.className = `scy-chip ${this.state.syncFilter === key ? "active" : ""}`;
    }
  }

  _onStoreEvent(ev) {
    if (this._destroyed || !ev) return;
    switch (ev.type) {
      case "loading_local":
        this._syncHeaderState();
        this._renderModelsList();
        break;
      case "models_updated":
        this._syncAllDynamicRegions();
        break;
      case "error_updated":
        if (ev.target === "manager") {
          this._syncManagerError();
        } else if (ev.target === "primary") {
          this._syncPrimaryRepoBar();
        }
        break;
      case "transfers_updated":
        this._transferWidget.sync();
        this._renderModelsList();
        break;
      case "task_transition":
        this._transferWidget.sync(true);
        this._renderModelsList();
        break;
      case "task_progress":
        this._transferWidget.updateProgress(ev.task);
        updateProgressElementInPlace(this._listEl, ev.task);
        break;
      default:
        break;
    }
  }

  openUploadTypePicker(anchorEl, modelObj) {
    const isAlreadySenc = Boolean(
      modelObj.is_encrypted || (modelObj.ext || "").toLowerCase() === ".senc"
    );
    openContextMenu(anchorEl, "选择上传到主远程仓库的方式", [
      {
        label: isAlreadySenc ? "原样上传 (.senc)" : "原样上传（保持原格式）",
        badge: isAlreadySenc ? "已加密" : null,
        onSelect: () => {
          void this.store.startUpload(modelObj, "raw");
        },
      },
      {
        label: "加密为 .senc 后上传",
        badge: isAlreadySenc ? "已是.senc" : "安全加密",
        disabled: isAlreadySenc,
        onSelect: () => {
          void this.store.startUpload(modelObj, "encrypt_senc");
        },
      },
    ]);
  }

  _renderModelsList() {
    if (!this._listEl || this._destroyed) return;
    const prevScroll = this._scrollEl ? this._scrollEl.scrollTop : 0;
    this._listEl.innerHTML = "";

    const { categories, counts, loadingLocal, primaryRepo } = this.store.state;
    const syncAvailable = Boolean(primaryRepo.configured && primaryRepo.synced);
    if (!syncAvailable && this.state.syncFilter !== "all") {
      this.state.syncFilter = "all";
    }

    const title = document.createElement("div");
    title.className = "scy-section-title";
    title.innerHTML = `
      <span>硬盘与仓库模型 (${counts.total || 0})</span>
      <span class="scy-hint">${loadingLocal ? "扫描中..." : ""}</span>
    `;
    this._listEl.appendChild(title);

    const search = this.state.searchText.trim().toLowerCase();
    const extFilter = this.state.extFilter;
    const syncFilter = this.state.syncFilter;

    let renderedCount = 0;

    for (const cat of categories) {
      const filteredModels = (cat.models || []).filter((m) => {
        if (extFilter !== "all" && (m.ext || "").toLowerCase() !== extFilter) {
          return false;
        }
        if (syncFilter !== "all" && m.sync_status !== syncFilter) {
          return false;
        }
        if (search) {
          const catMeta = this.store.getCategoryMeta(cat.name);
          const hay = `${cat.name} ${catMeta.display_hint || ""} ${m.name} ${m.relative_path} ${m.folder_label || ""}`.toLowerCase();
          if (!hay.includes(search)) return false;
        }
        return true;
      });

      if (filteredModels.length === 0) continue;
      renderedCount += filteredModels.length;

      const group = document.createElement("div");
      group.className = "scy-cat-group";

      const isCollapsed = this.state.collapsedCats.has(cat.name);
      const catMeta = this.store.getCategoryMeta(cat.name);
      const hintHtml = catMeta.display_hint
        ? `<span class="scy-cat-hint">(${escapeHtml(catMeta.display_hint)})</span>`
        : "";
      const ch = document.createElement("div");
      ch.className = "scy-cat-header";
      ch.title = (cat.folders || []).join("\n");
      ch.innerHTML = `
        <span class="scy-cat-label">
          <i class="mdi ${isCollapsed ? "mdi-chevron-right" : "mdi-chevron-down"}"></i>
          <span>${escapeHtml(cat.name)}</span>
          ${hintHtml}
        </span>
        <span class="scy-cat-count">${filteredModels.length}</span>
      `;
      ch.addEventListener("click", () => {
        if (this.state.collapsedCats.has(cat.name)) {
          this.state.collapsedCats.delete(cat.name);
        } else {
          this.state.collapsedCats.add(cat.name);
        }
        this._renderModelsList();
      });
      group.appendChild(ch);

      if (!isCollapsed) {
        const list = document.createElement("div");
        list.className = "scy-model-list";
        for (const model of filteredModels) {
          list.appendChild(this._renderLocalModelRow(model, cat));
        }
        group.appendChild(list);
      }

      this._listEl.appendChild(group);
    }

    if (renderedCount === 0 && !loadingLocal) {
      const empty = document.createElement("div");
      empty.className = "scy-empty";
      empty.textContent =
        search || extFilter !== "all" || syncFilter !== "all"
          ? "当前筛选条件下没有匹配的模型。"
          : "本地模型目录暂无权重文件，可切换至「模型下载」选项卡拉取权重。";
      this._listEl.appendChild(empty);
    }

    if (this._scrollEl) {
      this._scrollEl.scrollTop = prevScroll;
    }
  }

  _renderLocalModelRow(model, catObj) {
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

    const activeTask = this.store.findActiveTaskFor("any", {
      category: model.category,
      relativePath: model.relative_path,
      name: model.name,
      downloadUrl: model.download_url || "",
    });

    if (activeTask) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "scy-btn scy-btn-sm scy-btn-danger";
      cancelBtn.textContent = "取消";
      cancelBtn.addEventListener("click", () => {
        void this.store.cancelTransfer(activeTask.task_id);
      });
      actionWrap.appendChild(cancelBtn);
    } else {
      if (model.sync_status === "remote_only") {
        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = "scy-btn scy-btn-sm scy-btn-download";
        dlBtn.innerHTML = `<i class="mdi mdi-download"></i><span>下载</span>`;
        dlBtn.title = `从主远程仓库一键下载到 ${model.category}`;
        dlBtn.addEventListener("click", () => {
          void this.store.startDownload(
            {
              provider: model.provider,
              download_url: model.download_url,
              relative_subpath: model.relative_path,
              name: model.name,
              size: model.size,
            },
            model.category
          );
        });
        actionWrap.appendChild(dlBtn);
      } else if (model.sync_status === "local_only") {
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

      const moveBtn = document.createElement("button");
      moveBtn.type = "button";
      moveBtn.className = "scy-btn scy-btn-sm scy-btn-move";
      moveBtn.innerHTML = `<i class="mdi mdi-folder-move-outline"></i><span>改目录</span>`;
      moveBtn.title = "修改该模型的分类目录或子路径";
      moveBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this._openMoveModal(model, catObj);
      });
      actionWrap.appendChild(moveBtn);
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

    if (model.folder_label && (catObj?.folders?.length > 1 || model.folder_label !== model.category)) {
      parts.push(
        `<span class="scy-badge scy-badge-folder" title="${escapeHtml(model.base_dir || "")}">models/${escapeHtml(model.folder_label)}</span>`
      );
    }

    if (model.sync_status === "synced") {
      if (model.sync_status_detail === "synced_encrypted") {
        parts.push(
          `<span class="scy-badge scy-badge-synced-enc" title="${escapeHtml(model.remote_path || "")}">已同步 (.senc)</span>`
        );
      } else {
        parts.push(`<span class="scy-badge scy-badge-synced">已同步</span>`);
      }
    } else if (model.sync_status === "remote_only") {
      parts.push(`<span>仅主仓库</span>`);
    } else if (model.sync_status === "local_only") {
      parts.push(`<span style="color:#fb923c">仅本地</span>`);
    }
    meta.innerHTML = parts.join("");
    row.appendChild(meta);

    if (activeTask) {
      row.appendChild(buildProgressElement(activeTask));
    }

    return row;
  }

  _closeMoveModal() {
    if (this._activeModalCleanup) {
      this._activeModalCleanup();
      this._activeModalCleanup = null;
    }
  }

  _resolveLockedMoveScope(model) {
    const primaryRepo = this.store.state.primaryRepo;
    const syncBlocked = Boolean(primaryRepo.configured && !primaryRepo.synced);

    if (model.sync_status === "synced") {
      return {
        lockedScope: "both",
        syncBlocked,
        reason:
          model.sync_status_detail === "synced_encrypted"
            ? "该模型已在本地与主仓库同步（本地明文 <-> 主仓库 .senc），强制同时修改两侧目录。"
            : "该模型已在本地与主仓库同步，强制同时修改两侧目录。",
      };
    }
    if (model.sync_status === "remote_only") {
      return {
        lockedScope: "remote",
        syncBlocked,
        reason: "该模型仅存在于主远程仓库，仅可修改主仓库目录。",
      };
    }
    return {
      lockedScope: "local",
      syncBlocked,
      reason: primaryRepo.configured
        ? "该模型仅存在于本地，仅可修改本地目录。"
        : "未配置主远程仓库，仅可修改本地目录。",
    };
  }

  _openMoveModal(model) {
    this._closeMoveModal();
    closeContextMenu();

    const { lockedScope, syncBlocked, reason } = this._resolveLockedMoveScope(model);
    const categoriesMeta = this.store.state.categoryDetails.length > 0
      ? this.store.state.categoryDetails
      : (this.store.state.availableCategories || []).map((name) => this.store.getCategoryMeta(name));

    const backdrop = document.createElement("div");
    backdrop.className = "scy-modal-backdrop";

    const modal = document.createElement("div");
    modal.className = "scy-modal";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.addEventListener("click", (ev) => ev.stopPropagation());

    // Header
    const hdr = document.createElement("div");
    hdr.className = "scy-modal-header";
    hdr.innerHTML = `<span><i class="mdi mdi-folder-move-outline"></i> 修改模型目录</span>`;
    const closeTopBtn = document.createElement("button");
    closeTopBtn.type = "button";
    closeTopBtn.className = "scy-banner-close";
    closeTopBtn.textContent = "✕";
    closeTopBtn.addEventListener("click", () => this._closeMoveModal());
    hdr.appendChild(closeTopBtn);
    modal.appendChild(hdr);

    // Body
    const body = document.createElement("div");
    body.className = "scy-modal-body";

    // Current model info box
    const infoBox = document.createElement("div");
    infoBox.className = "scy-info-box";
    const fmtLabel = model.is_encrypted ? ".senc (加密权重)" : (model.ext || "未知格式");
    const syncText =
      model.sync_status === "synced"
        ? model.sync_status_detail === "synced_encrypted"
          ? "已同步（本地明文 <-> 主仓库 .senc）"
          : "已同步"
        : model.sync_status === "remote_only"
          ? "仅主仓库"
          : model.sync_status === "local_only"
            ? "仅本地"
            : "本地";
    const localLabel =
      model.sync_status === "remote_only"
        ? "无（仅远端）"
        : model.folder_label
          ? `models/${model.folder_label}/${model.relative_path}`
          : model.full_path || `${model.category}/${model.relative_path}`;
    const remoteLabel = model.remote_path || (this.store.state.primaryRepo.configured ? "无" : "未配置主仓库");

    infoBox.innerHTML = `
      <div><b>模型名称：</b>${escapeHtml(model.name)}</div>
      <div><b>格式 / 状态：</b>${escapeHtml(fmtLabel)} · ${escapeHtml(syncText)}</div>
      <div><b>当前本地路径：</b>${escapeHtml(localLabel)}</div>
      <div><b>当前主仓库路径：</b>${escapeHtml(remoteLabel)}</div>
    `;
    body.appendChild(infoBox);

    if (syncBlocked) {
      const warn = document.createElement("div");
      warn.className = "scy-banner-warn";
      warn.textContent = "主远程仓库同步失败，请先刷新同步后再修改目录（防止未知远端状态导致失步）。";
      body.appendChild(warn);
    }

    // Scope section (strictly locked)
    const scopeField = document.createElement("div");
    scopeField.className = "scy-field";
    const scopeLabel = document.createElement("div");
    scopeLabel.className = "scy-field-label";
    scopeLabel.textContent = "修改范围（按同步状态严格锁定）";
    scopeField.appendChild(scopeLabel);

    const scopeGroup = document.createElement("div");
    scopeGroup.className = "scy-scope-group";
    for (const opt of [
      { value: "both", label: "同时修改本地与主仓库目录 (both)" },
      { value: "local", label: "仅修改本地目录 (local)" },
      { value: "remote", label: "仅修改主仓库目录 (remote)" },
    ]) {
      const isSelected = opt.value === lockedScope;
      const isDisabled = !isSelected || syncBlocked;
      const rowLabel = document.createElement("label");
      rowLabel.className = `scy-scope-option ${isSelected ? "selected" : ""} ${isDisabled && !isSelected ? "disabled" : ""}`;

      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "scy-move-scope";
      radio.value = opt.value;
      radio.checked = isSelected;
      radio.disabled = isDisabled;
      rowLabel.appendChild(radio);

      const span = document.createElement("span");
      span.textContent = opt.label;
      rowLabel.appendChild(span);
      scopeGroup.appendChild(rowLabel);
    }
    scopeField.appendChild(scopeGroup);

    const scopeHint = document.createElement("div");
    scopeHint.className = "scy-hint";
    scopeHint.textContent = reason;
    scopeField.appendChild(scopeHint);
    body.appendChild(scopeField);

    // Target category select
    const catField = document.createElement("div");
    catField.className = "scy-field";
    const catLabel = document.createElement("label");
    catLabel.className = "scy-field-label";
    catLabel.textContent = "目标分类目录";
    catField.appendChild(catLabel);

    const catSelect = document.createElement("select");
    catSelect.className = "scy-select";
    catSelect.style.width = "100%";
    for (const c of categoriesMeta) {
      const o = document.createElement("option");
      o.value = c.name;
      const aliasStr = (c.aliases || []).slice(0, 3).join(", ");
      const hintParts = [];
      if (c.display_hint) hintParts.push(c.display_hint);
      else if (aliasStr) hintParts.push(aliasStr);
      o.textContent = hintParts.length > 0 ? `${c.name} (${hintParts.join(" / ")})` : c.name;
      if (c.name === model.category) o.selected = true;
      catSelect.appendChild(o);
    }
    catField.appendChild(catSelect);
    body.appendChild(catField);

    // Target folder index (path_index) for local/both moves
    const folderField = document.createElement("div");
    folderField.className = "scy-field";
    const folderLabel = document.createElement("label");
    folderLabel.className = "scy-field-label";
    folderLabel.textContent = "目标本地磁盘目录 (path_index)";
    folderField.appendChild(folderLabel);

    const folderSelect = document.createElement("select");
    folderSelect.className = "scy-select";
    folderSelect.style.width = "100%";
    folderField.appendChild(folderSelect);
    body.appendChild(folderField);

    const syncFolderOptions = () => {
      if (lockedScope === "remote") {
        folderField.style.display = "none";
        return;
      }
      folderField.style.display = "flex";
      const meta = this.store.getCategoryMeta(catSelect.value);
      const folders = meta.folders || [];
      folderSelect.innerHTML = "";
      if (folders.length === 0) {
        const o = document.createElement("option");
        o.value = "0";
        o.textContent = `默认目录 (models/${catSelect.value})`;
        folderSelect.appendChild(o);
        folderSelect.disabled = true;
        return;
      }
      const preferredIdx =
        catSelect.value === model.category && typeof model.path_index === "number" && model.path_index >= 0
          ? model.path_index
          : typeof meta.default_path_index === "number"
            ? meta.default_path_index
            : 0;
      folders.forEach((fPath, idx) => {
        const o = document.createElement("option");
        o.value = String(idx);
        const base = fPath.replace(/\\/g, "/").split("/").filter(Boolean).pop() || fPath;
        o.textContent = `[${idx}] ${base} — ${fPath}`;
        if (idx === preferredIdx) o.selected = true;
        folderSelect.appendChild(o);
      });
      folderSelect.disabled = folders.length <= 1;
    };
    syncFolderOptions();
    catSelect.addEventListener("change", syncFolderOptions);

    // Optional dst_relative_path
    const relField = document.createElement("div");
    relField.className = "scy-field";
    const relLabel = document.createElement("label");
    relLabel.className = "scy-field-label";
    relLabel.textContent = "目标相对路径 / 文件名（可选，留空保持原相对路径）";
    relField.appendChild(relLabel);

    const relInput = document.createElement("input");
    relInput.type = "text";
    relInput.className = "scy-input";
    relInput.value = model.relative_path || model.name || "";
    relInput.placeholder = model.relative_path || model.name || "";
    relField.appendChild(relInput);
    body.appendChild(relField);

    // Overwrite checkbox (default unchecked)
    const overwriteRow = document.createElement("label");
    overwriteRow.className = "scy-checkbox-row";
    const overwriteChk = document.createElement("input");
    overwriteChk.type = "checkbox";
    overwriteChk.checked = false;
    overwriteRow.appendChild(overwriteChk);
    const overwriteText = document.createElement("span");
    overwriteText.textContent = "目标已存在时覆盖（默认关闭）";
    overwriteRow.appendChild(overwriteText);
    body.appendChild(overwriteRow);

    // Modal error slot
    const modalErrEl = document.createElement("div");
    modalErrEl.style.display = "none";
    modalErrEl.style.margin = "0";
    body.appendChild(modalErrEl);

    modal.appendChild(body);

    // Footer
    const footer = document.createElement("div");
    footer.className = "scy-modal-footer";

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "scy-btn";
    cancelBtn.textContent = "取消";
    cancelBtn.addEventListener("click", () => this._closeMoveModal());

    const submitBtn = document.createElement("button");
    submitBtn.type = "button";
    submitBtn.className = "scy-btn scy-btn-primary";
    submitBtn.disabled = syncBlocked;
    submitBtn.textContent = "确认修改";

    let submitting = false;
    let moveAc = null;

    submitBtn.addEventListener("click", async () => {
      if (submitting || syncBlocked || this._destroyed) return;
      const dstCategory = catSelect.value;
      const dstRel = relInput.value.trim() || model.relative_path;
      const dstPathIndex =
        lockedScope === "remote" ? null : Number.parseInt(folderSelect.value || "0", 10);

      submitting = true;
      submitBtn.disabled = true;
      submitBtn.textContent = "提交中...";
      renderDismissibleBanner(modalErrEl, "");

      moveAc = this._newAbortController();
      try {
        await this.store.startMove(
          {
            scope: lockedScope,
            src_category: model.category,
            relative_path: model.relative_path,
            src_path_index:
              typeof model.path_index === "number" && model.path_index >= 0 ? model.path_index : null,
            remote_relative_path: model.remote_relative_path || null,
            dst_category: dstCategory,
            dst_relative_path: dstRel,
            dst_remote_relative_path: null,
            dst_path_index: Number.isNaN(dstPathIndex) ? null : dstPathIndex,
            overwrite: Boolean(overwriteChk.checked),
          },
          { signal: moveAc.signal }
        );
        if (!this._destroyed) {
          this._closeMoveModal();
        }
      } catch (err) {
        if (err?.name === "AbortError" || this._destroyed) return;
        const suffix =
          err?.status === 409 && !overwriteChk.checked
            ? "（若确认覆盖已有文件，请勾选「目标已存在时覆盖」后重试）"
            : "";
        renderDismissibleBanner(modalErrEl, `${err?.message || err}${suffix}`, {
          onDismiss: () => renderDismissibleBanner(modalErrEl, ""),
        });
        modalErrEl.style.margin = "0";
      } finally {
        if (moveAc) {
          this._releaseAbortController(moveAc);
          moveAc = null;
        }
        submitting = false;
        if (!this._destroyed && submitBtn.isConnected) {
          submitBtn.disabled = syncBlocked;
          submitBtn.textContent = "确认修改";
        }
      }
    });

    footer.appendChild(cancelBtn);
    footer.appendChild(submitBtn);
    modal.appendChild(footer);

    backdrop.appendChild(modal);
    document.body.appendChild(backdrop);

    const onBackdropClick = () => {
      if (!submitting) this._closeMoveModal();
    };
    const onEsc = (ev) => {
      if (ev.key === "Escape" && !submitting) this._closeMoveModal();
    };
    backdrop.addEventListener("click", onBackdropClick);
    document.addEventListener("keydown", onEsc);

    this._activeModalCleanup = () => {
      if (moveAc) {
        moveAc.abort();
        this._releaseAbortController(moveAc);
        moveAc = null;
      }
      document.removeEventListener("keydown", onEsc);
      backdrop.removeEventListener("click", onBackdropClick);
      backdrop.remove();
    };
  }
}

app.registerExtension({
  name: "SafeComfyUI.ModelHub",
  async setup(appInstance) {
    ensureStylesheet();
    hubStore.setApp(appInstance);
    hubStore.ensureGlobalWsListener();

    let downloadController = null;
    let repoManagerController = null;

    appInstance.extensionManager.registerSidebarTab({
      id: "safe-comfyui-model-download",
      icon: "mdi mdi-cloud-download-outline",
      title: "Safe-ComfyUI 模型下载",
      tooltip: "从 HuggingFace / ModelScope / GitHub / Git / Civitai 检索并下载模型权重",
      label: "模型下载",
      type: "custom",
      render(el) {
        if (downloadController) {
          downloadController.destroy();
          downloadController = null;
        }
        downloadController = new ModelDownloadTabController(el, hubStore);
        downloadController.init();
      },
      destroy() {
        if (downloadController) {
          downloadController.destroy();
          downloadController = null;
        }
      },
    });

    appInstance.extensionManager.registerSidebarTab({
      id: "safe-comfyui-repo-manager",
      icon: "mdi mdi-source-repository",
      title: "Safe-ComfyUI 仓库管理",
      tooltip: "本地模型分类管理、主仓库三态同步、上传及目录迁移",
      label: "仓库管理",
      type: "custom",
      render(el) {
        if (repoManagerController) {
          repoManagerController.destroy();
          repoManagerController = null;
        }
        repoManagerController = new RepoManagerTabController(el, hubStore);
        repoManagerController.init();
      },
      destroy() {
        if (repoManagerController) {
          repoManagerController.destroy();
          repoManagerController = null;
        }
      },
    });
  },
});
