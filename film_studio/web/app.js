const STAGES = [
  "PHASE_A_INTENT", "GATE_INTENT", "PHASE_A_PLAN",
  "PHASE_B_ASSETS", "PHASE_C_ASSET_QA", "GATE_ASSETS",
  "PHASE_C_SCRIPT_SHOTS", "GATE_SHOTS", "PHASE_B_KEYFRAMES",
  "PHASE_D_RENDER", "PHASE_E_ASSEMBLE", "COMPLETED"
];

const STAGE_LABELS = {
  INIT: "初始化",
  PHASE_A_INTENT: "意图分析",
  GATE_INTENT: "确认规格",
  PHASE_A_PLAN: "规划与剧本",
  PHASE_B_ASSETS: "资产定妆",
  PHASE_C_ASSET_QA: "资产质检",
  GATE_ASSETS: "确认定妆",
  PHASE_C_SCRIPT_SHOTS: "分镜拆解",
  GATE_SHOTS: "确认分镜",
  PHASE_B_KEYFRAMES: "首帧融合",
  PHASE_D_RENDER: "H3 视频渲染",
  PHASE_E_ASSEMBLE: "FFmpeg 合成",
  COMPLETED: "全片完成"
};

const WORKFLOW_MODE_LABELS = {
  standard: "标准导演",
  ref_only: "纯Ref2V免首帧",
  h3_direct: "H3极速直出"
};

const DELIVERY_TARGET_LABELS = {
  video: "完整视频",
  keyframes: "分镜图画册",
  prompts: "剧本与提示词",
  assets: "定妆资产图"
};

const HARD_SYNC_EVENTS = new Set([
  "stage.completed", "gate.paused", "gate.approved", "gate.auto_approved",
  "gate.rejected", "project.completed", "project.failed", "project.rolled_back",
  "project.delivery_target_updated", "shot.continuity_adjusted", "shot.inspected", "copilot.replied"
]);

let currentStudio = "film"; // image_studio | library | film
let currentProjectId = null;
let currentProject = null;
let currentArtifacts = null;
let pendingUploads = [];
let pendingLibraryAssets = []; // [{ asset_id, name }]
let projectES = null;
let activeTab = "spec";
let liveStageHint = "";
let cachedVlmConfig = null;

const $ = (id) => document.getElementById(id);

function showToast(msg, type = "info") {
  const box = $("toast-container");
  if (!box) return;
  const el = document.createElement("div");
  el.className = `toast ${type === "ok" ? "ok" : (type === "error" ? "error" : "")}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => { el.remove(); }, 3400);
}

function escapeHtml(str) {
  return String(str || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(str) { return escapeHtml(str); }

function autoResizeTextarea(el) {
  if (!el) return;
  el.style.height = "auto";
  const next = Math.max(108, Math.min(460, el.scrollHeight + 4));
  el.style.height = `${next}px`;
}

function autoResizeAll(root = document) {
  root.querySelectorAll("textarea").forEach((ta) => {
    autoResizeTextarea(ta);
    if (!ta.dataset.autoresizeBound) {
      ta.dataset.autoresizeBound = "1";
      ta.addEventListener("input", () => autoResizeTextarea(ta));
    }
  });
}

function isEditingActiveTab() {
  const active = document.activeElement;
  if (!active || !["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)) return false;
  return Boolean(active.closest("#tab-spec, #tab-assets, #tab-shots, #gate-bar"));
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function appendLog(msg) {
  const el = $("sse-log");
  if (!el) return;
  el.textContent = (el.textContent + `[${new Date().toLocaleTimeString()}] ${msg}\n`).slice(-20000);
  el.scrollTop = el.scrollHeight;
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("film_studio_theme", next);
  if ($("btn-theme")) {
    $("btn-theme").textContent = next === "dark" ? "浅色主题" : "深色主题";
  }
}

function switchStudio(studioName, opts = {}) {
  currentStudio = studioName;
  document.querySelectorAll(".studio-nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.studio === studioName);
  });

  $("view-image-studio")?.classList.toggle("hidden", studioName !== "image_studio");
  $("view-library")?.classList.toggle("hidden", studioName !== "library");

  const inFilmMode = studioName === "film";
  if (!inFilmMode) {
    $("empty-state")?.classList.add("hidden");
    $("project-view")?.classList.add("hidden");
    $("gate-bar")?.classList.add("hidden");
    $("copilot-drawer")?.classList.add("hidden");
    if (studioName === "image_studio" && window.renderImageStudioView) window.renderImageStudioView();
    if (studioName === "library" && window.renderLibraryView) window.renderLibraryView();
    return;
  }

  if (opts.forceWelcome || !currentProjectId) {
    showWelcomeView();
  } else {
    $("empty-state")?.classList.add("hidden");
    $("project-view")?.classList.remove("hidden");
    if (currentProject) renderProjectHeader();
  }
}

window.StudioBridge = {
  api,
  showToast,
  escapeHtml,
  escapeAttr,
  autoResizeAll,
  switchStudio,
  sendLibraryAssetToImageStudio(asset) {
    if (window.addStudioLibraryRef) window.addStudioLibraryRef(asset);
    switchStudio("image_studio");
    showToast(`已将「${asset.name}」送入自由生图工坊`, "ok");
  },
  sendLibraryAssetToFilm(asset, presetWorkflowMode = "standard") {
    if (!pendingLibraryAssets.some((x) => x.asset_id === asset.asset_id)) {
      pendingLibraryAssets.push({ asset_id: asset.asset_id, name: asset.name });
    }
    switchStudio("film", { forceWelcome: true });
    if ($("new-workflow-mode")) $("new-workflow-mode").value = presetWorkflowMode;
    if ($("new-delivery-target")) $("new-delivery-target").value = "video";
    syncWelcomePresetPills();
    renderPendingRefs();
    showToast(`已挂载素材「${asset.name}」到新建画布`, "ok");
  },
};

async function refreshHeader() {
  try {
    const [resSnap, backends, vlmCfg] = await Promise.all([
      api("/api/resources/status"),
      api("/api/backends"),
      api("/api/vlm").catch(() => null),
    ]);
    $("resource-bar").innerHTML = `
      <span class="pill">${resSnap.active_phase}</span>
      <span class="pill">RAM: ${resSnap.ram_available_gib} GiB</span>
      <span class="pill">VRAM: ${resSnap.gpu_free_mib}/${resSnap.gpu_total_mib} MiB</span>
      <span class="pill ${resSnap.vlm_online ? "ok" : ""}">VLM ${resSnap.vlm_online ? "在线" : "空闲"}</span>
      <span class="pill ${resSnap.comfy_online ? "ok" : ""}">ComfyUI ${resSnap.comfy_online ? "在线" : "空闲"}</span>
    `;
    const imgRoute = Object.entries(backends.image?.routing || {}).map(([k, v]) => `${k}=${v}`).join(", ");
    const vidDef = backends.video?.default || "-";
    const brainText = vlmCfg ? `大脑: ${vlmCfg.mode === "remote" ? `外接(${vlmCfg.model})` : `本地(${vlmCfg.model})`} | ` : "";
    $("backend-summary").textContent = `${brainText}图像路由: ${imgRoute || "-"} | 视频后端: ${vidDef}`;
    if (vlmCfg && $("vlm-mode-badge")) {
      $("vlm-mode-badge").textContent = `${vlmCfg.mode === "remote" ? "外接" : "本地"} · ${vlmCfg.model || "-"}`;
    }
    if ($("sidebar-hw-dot") && $("sidebar-hw-text")) {
      const online = resSnap.vlm_online || resSnap.comfy_online || (vlmCfg?.mode === "remote");
      $("sidebar-hw-dot").className = `dot ${currentProject?.is_running ? "pulse" : (online ? "ok" : "")}`;
      const freeGib = resSnap.gpu_free_mib > 0 ? `${(resSnap.gpu_free_mib / 1024).toFixed(1)}G` : "-";
      $("sidebar-hw-text").textContent = `${vlmCfg?.mode === "remote" ? "外接大脑" : "本地大脑"} · 空闲显存 ${freeGib}`;
    }
  } catch (err) {
    appendLog(`状态刷新失败: ${err.message}`);
  }
}

async function refreshProjects() {
  const data = await api("/api/projects");
  const ul = $("project-list");
  if (!data.projects?.length) {
    ul.innerHTML = `<li class="muted small" style="padding:8px;">暂无项目，点击上方新建</li>`;
    return;
  }
  ul.innerHTML = data.projects.map((p) => `
    <li class="project-item ${p.project_id === currentProjectId ? "active" : ""}" data-id="${p.project_id}">
      <div class="proj-row">
        <div>
          <div class="proj-name">${escapeHtml(p.title || p.project_id)}</div>
          <div class="muted small">${WORKFLOW_MODE_LABELS[p.workflow_mode] || "标准导演"} · ${DELIVERY_TARGET_LABELS[p.delivery_target] || "完整视频"} · ${STAGE_LABELS[p.current_stage] || p.current_stage}</div>
        </div>
        <button class="del-proj-btn" data-del="${p.project_id}" title="删除项目">×</button>
      </div>
    </li>
  `).join("");
  ul.querySelectorAll(".project-item").forEach((li) => {
    li.onclick = (e) => {
      if (e.target.closest(".del-proj-btn")) return;
      selectProject(li.dataset.id);
    };
  });
  ul.querySelectorAll(".del-proj-btn").forEach((btn) => {
    btn.onclick = async (e) => {
      e.stopPropagation();
      const pid = btn.dataset.del;
      if (!confirm(`确定永久删除项目 ${pid} 吗？`)) return;
      try {
        await api(`/api/projects/${pid}`, { method: "DELETE" });
        if (currentProjectId === pid) showWelcomeView(false);
        showToast("项目已删除", "ok");
        await refreshProjects();
      } catch (err) {
        showToast(err.message, "error");
      }
    };
  });
}

function syncWelcomePresetPills() {
  const wf = $("new-workflow-mode")?.value || "standard";
  const dt = $("new-delivery-target")?.value || "video";
  document.querySelectorAll(".welcome-preset-pill").forEach((btn) => {
    const matched = btn.dataset.wf === wf && btn.dataset.dt === dt;
    btn.classList.toggle("active", matched);
  });
}

function showWelcomeView() {
  currentProjectId = null;
  currentProject = null;
  currentArtifacts = null;
  if (projectES) { projectES.close(); projectES = null; }
  $("view-image-studio")?.classList.add("hidden");
  $("view-library")?.classList.add("hidden");
  $("project-view").classList.add("hidden");
  $("gate-bar").classList.add("hidden");
  $("copilot-drawer")?.classList.add("hidden");
  $("empty-state").classList.remove("hidden");
  document.querySelectorAll(".project-item").forEach((el) => el.classList.remove("active"));
  syncWelcomePresetPills();
  renderPendingRefs();
}

async function selectProject(projectId) {
  currentProjectId = projectId;
  currentProject = null;
  currentArtifacts = null;
  switchStudio("film");
  $("empty-state").classList.add("hidden");
  $("project-view").classList.remove("hidden");
  connectProjectSSE(projectId);
  await reloadCurrentProject(true);
  await refreshProjects();
}

async function reloadCurrentProject(forceTabRender = true) {
  const pid = currentProjectId;
  if (!pid) return;
  const [proj, art] = await Promise.all([
    api(`/api/projects/${pid}`),
    api(`/api/projects/${pid}/artifacts`),
  ]);
  if (currentProjectId !== pid) return;
  currentProject = proj;
  currentArtifacts = art;
  renderProjectHeader();
  if (!$("copilot-drawer")?.classList.contains("hidden")) {
    renderCopilotDrawer();
  }
  if (forceTabRender || !isEditingActiveTab()) {
    renderCurrentTab();
  }
}

function connectProjectSSE(projectId) {
  if (projectES) projectES.close();
  liveStageHint = "";
  $("sse-log").textContent = "";
  $("sse-status").textContent = "连接中...";
  projectES = new EventSource(`/api/projects/${projectId}/events?after=0`);
  projectES.onopen = () => { $("sse-status").textContent = "已连接"; };
  projectES.onerror = () => { $("sse-status").textContent = "重连中"; };
  [
    "project.created", "project.completed", "project.failed", "project.rolled_back",
    "project.workflow_mode_updated", "project.delivery_target_updated",
    "stage.started", "stage.completed", "stage.jumped", "stage.retrying",
    "gate.paused", "gate.approved", "gate.auto_approved", "gate.rejected",
    "react.step", "react.finished", "intent.analyzed", "intent.updated",
    "asset.generated", "asset.inspected", "keyframe.composed", "keyframe.inspected",
    "shot.rendered", "shot.invalidated", "shot.revised", "shot.rewritten",
    "shot.continuity_adjusted", "shot.inspected", "copilot.replied", "film.assembled"
  ].forEach((evName) => {
    projectES.addEventListener(evName, (e) => {
      appendLog(`${evName}: ${e.data}`);
      let payload = {};
      try { payload = JSON.parse(e.data || "{}")?.payload || JSON.parse(e.data || "{}") || {}; } catch (_) {}
      if (evName === "stage.started") {
        liveStageHint = `正在执行 ${STAGE_LABELS[payload.stage] || payload.stage || ""}...`;
      } else if (evName === "react.step") {
        liveStageHint = `规划思考第 ${payload.step_id || "?"} 步 (${payload.tool_name || payload.action || "..."})`;
      } else if (evName === "stage.retrying") {
        liveStageHint = `${STAGE_LABELS[payload.stage] || payload.stage} 第 ${payload.attempt || "?"} 次重试中：${payload.error || ""}`;
      } else if (evName === "asset.generated") {
        liveStageHint = `已生成资产 ${payload.asset_id || ""}`;
      } else if (evName === "keyframe.composed") {
        liveStageHint = `已合成第 #${payload.shot_id || "?"} 镜首帧`;
      } else if (evName === "keyframe.inspected") {
        liveStageHint = payload.retried
          ? `第 #${payload.shot_id || "?"} 镜首帧质检未过(${payload.score}分)，已自动重绘`
          : `第 #${payload.shot_id || "?"} 镜首帧质检通过(${payload.score}分)`;
      } else if (evName === "shot.continuity_adjusted") {
        liveStageHint = `已根据第 #${payload.prev_shot_id || "?"} 镜尾帧微调第 #${payload.shot_id || "?"} 镜起势`;
      } else if (evName === "shot.inspected") {
        liveStageHint = `第 #${payload.shot_id || "?"} 镜视频抽帧质检 (${payload.score ?? "?"}分)`;
      } else if (evName === "shot.rendered") {
        liveStageHint = `已渲染第 #${payload.shot_id || "?"} 镜视频`;
      } else if (HARD_SYNC_EVENTS.has(evName)) {
        liveStageHint = "";
      }
      reloadCurrentProject(HARD_SYNC_EVENTS.has(evName));
      refreshHeader();
      if (HARD_SYNC_EVENTS.has(evName)) refreshProjects();
    });
  });
}

function computeSkippedStages(wfMode, deliveryTarget) {
  const skipped = new Set();
  if (wfMode === "ref_only" || wfMode === "h3_direct") {
    skipped.add("PHASE_B_KEYFRAMES");
  }
  if (deliveryTarget === "prompts") {
    ["PHASE_B_ASSETS", "PHASE_C_ASSET_QA", "GATE_ASSETS", "PHASE_B_KEYFRAMES", "PHASE_D_RENDER", "PHASE_E_ASSEMBLE"].forEach((s) => skipped.add(s));
  } else if (deliveryTarget === "assets") {
    ["PHASE_C_SCRIPT_SHOTS", "GATE_SHOTS", "PHASE_B_KEYFRAMES", "PHASE_D_RENDER", "PHASE_E_ASSEMBLE"].forEach((s) => skipped.add(s));
  } else if (deliveryTarget === "keyframes") {
    ["PHASE_D_RENDER", "PHASE_E_ASSEMBLE"].forEach((s) => skipped.add(s));
  }
  return skipped;
}

function renderProjectHeader() {
  const p = currentProject;
  if (!p) return;
  const wfLabel = WORKFLOW_MODE_LABELS[p.workflow_mode] || "标准导演";
  const dtLabel = DELIVERY_TARGET_LABELS[p.delivery_target] || "完整视频";
  $("proj-title").textContent = `${p.title || p.project_id}`;
  $("proj-meta").textContent = `ID: ${p.project_id} · 流程: ${wfLabel} · 交付: ${dtLabel} · 闸门: ${p.run_mode} · 当前: ${STAGE_LABELS[p.current_stage] || p.current_stage}`;

  if ($("proj-workflow-mode")) {
    $("proj-workflow-mode").value = p.workflow_mode || "standard";
    $("proj-workflow-mode").disabled = !!p.is_running;
  }
  if ($("proj-delivery-target")) {
    $("proj-delivery-target").value = p.delivery_target || "video";
    $("proj-delivery-target").disabled = !!p.is_running;
  }

  const paused = p.status === "paused_at_gate";
  const canRollback = !p.is_running && p.current_stage !== "INIT";
  $("rollback-bar").classList.toggle("hidden", !canRollback);
  $("gate-bar").classList.toggle("hidden", !paused || currentStudio !== "film");
  $("btn-run").disabled = !!p.is_running;
  $("btn-run").textContent = p.is_running ? "运行中..." : (p.status === "completed" ? "已交付完成" : "启动 / 断点续跑");
  if ($("btn-toggle-copilot")) {
    const dmem = currentArtifacts?.director_memory || {};
    const prefCount = (dmem.user_preferences || []).length + (dmem.style_rules || []).length + Object.keys(dmem.continuity_notes || {}).length;
    $("btn-toggle-copilot").textContent = prefCount > 0 ? `🧠 AI 导演副手 (${prefCount})` : "🧠 AI 导演副手";
  }

  if (paused) {
    $("gate-bar-title").textContent = `等待导演审核：${STAGE_LABELS[p.active_gate] || p.active_gate}`;
    const rb = $("rollback-target");
    if (p.active_gate === "GATE_INTENT") rb.value = "PHASE_A_INTENT";
    else if (p.active_gate === "GATE_ASSETS") rb.value = "PHASE_A_PLAN";
    else if (p.active_gate === "GATE_SHOTS") rb.value = "PHASE_C_SCRIPT_SHOTS";
  }

  const banner = $("proj-banner");
  banner.className = "proj-banner";
  if (p.status === "failed") {
    banner.classList.add("error");
    banner.innerHTML = `<span class="dot"></span><span>执行失败：${escapeHtml(p.error || "未知错误")}。可修改下方规格/提示词后点击「启动 / 断点续跑」，或直接选择上方回退节点重跑。</span>`;
  } else if (paused) {
    banner.classList.add("gate");
    banner.innerHTML = `<span class="dot pulse"></span><span>当前停在「${escapeHtml(STAGE_LABELS[p.active_gate] || p.active_gate)}」，请在下方核对或修改内容，然后点击底部栏「批准闸门并继续」。</span>`;
  } else if (p.is_running || p.status === "running") {
    banner.classList.add("running");
    banner.innerHTML = `<span class="dot pulse"></span><span>${escapeHtml(liveStageHint || `正在运行 ${STAGE_LABELS[p.current_stage] || p.current_stage}，模型推理通常耗时数秒至数分钟...`)}</span>`;
  } else if (p.status === "completed") {
    banner.classList.add("ok");
    const upgradeTip = p.delivery_target !== "video"
      ? `如需继续出图或生成视频，可在右上角将交付终点切换为「完整视频 / 分镜图画册」并继续运行。`
      : `可在下方预览成片，或随时通过上方回退条重改任意阶段。`;
    banner.innerHTML = `<span class="dot ok"></span><span>已按目标【${escapeHtml(dtLabel)}】交付完成。${upgradeTip}</span>`;
  } else {
    banner.classList.add("hidden");
    banner.innerHTML = "";
  }

  const doneSet = new Set(p.completed_stages || []);
  const skippedInMode = computeSkippedStages(p.workflow_mode || "standard", p.delivery_target || "video");
  $("stepper").innerHTML = STAGES.map((st) => {
    const cls = ["step"];
    if (doneSet.has(st)) cls.push("done");
    else if (skippedInMode.has(st)) cls.push("skipped");
    if (p.current_stage === st) cls.push("current");
    return `<span class="${cls.join(" ")}">${STAGE_LABELS[st] || st}</span>`;
  }).join("");
}

function renderCurrentTab() {
  if (!currentProject || !currentArtifacts) return;
  ["spec", "assets", "shots", "final"].forEach((t) => {
    $(`tab-${t}`).classList.toggle("hidden", t !== activeTab);
  });
  if (activeTab === "spec") renderSpecTab();
  if (activeTab === "assets") renderAssetsTab();
  if (activeTab === "shots") renderShotsTab();
  if (activeTab === "final") renderFinalTab();
}

function deriveQuestionOptions(qText, structuredItem) {
  if (Array.isArray(structuredItem?.options) && structuredItem.options.length) {
    return structuredItem.options.map((o) => String(o).trim()).filter(Boolean);
  }
  const text = String(qText || "").trim();
  const parenMatch = text.match(/[（(]([^（）()\n]*[\/|、][^（）()\n]*)[）)]/);
  if (parenMatch) {
    const parts = parenMatch[1].split(/[\/|、]/).map((s) => s.trim()).filter(Boolean);
    if (parts.length >= 2) return parts.slice(0, 4);
  }
  const eitherMatch = text.match(/是(.+?)还是(.+?)[？?。!！]?$/);
  if (eitherMatch) {
    const a = eitherMatch[1].trim();
    const b = eitherMatch[2].trim();
    if (a && b) return [a, b];
  }
  if (/是否/.test(text)) return ["需要", "不需要"];
  return ["按默认建议"];
}

function buildClarifyViewItems(intent) {
  const structured = Array.isArray(intent?.constraints?.clarifying_items) ? intent.constraints.clarifying_items : [];
  const rawQuestions = Array.isArray(intent?.clarifying_questions) ? intent.clarifying_questions : [];
  const savedAnswers = Array.isArray(intent?.constraints?.director_answers) ? intent.constraints.director_answers : [];
  const savedMap = new Map(savedAnswers.map((a) => [String(a?.question || "").trim(), String(a?.answer || "").trim()]));

  const items = [];
  const seen = new Set();
  structured.forEach((it) => {
    const q = String(it?.question || "").trim();
    if (!q || seen.has(q)) return;
    seen.add(q);
    const options = deriveQuestionOptions(q, it);
    const saved = savedMap.get(q);
    const defVal = String(it?.default_option || "").trim();
    items.push({ question: q, options, answer: saved != null ? saved : defVal });
  });
  rawQuestions.forEach((qRaw) => {
    const q = String(qRaw || "").trim();
    if (!q || seen.has(q)) return;
    seen.add(q);
    const options = deriveQuestionOptions(q, null);
    const saved = savedMap.get(q);
    items.push({ question: q, options, answer: saved != null ? saved : "" });
  });
  return items;
}

function collectSpecFormPayload() {
  const answers = Array.from(document.querySelectorAll("#tab-spec .clarify-item")).map((itemEl) => ({
    question: itemEl.dataset.question || "",
    answer: (itemEl.querySelector(".clarify-answer-input")?.value || "").trim(),
  })).filter((a) => a.question);
  return {
    title: $("in-title").value,
    genre: $("in-genre").value,
    aspect_ratio: $("in-aspect").value,
    target_duration_sec: Number($("in-dur").value) || 20,
    default_shot_sec: Number($("in-shot-sec").value) || 5,
    spoken_dialogue_needed: $("in-dialogue").checked,
    language: $("in-lang").value,
    visual_style: $("in-style").value,
    summary: $("in-summary").value,
    constraints: { director_answers: answers },
  };
}

function renderSpecTab() {
  const el = $("tab-spec");
  const intent = currentArtifacts?.intent_spec;
  const script = currentArtifacts?.script_md || "";
  const dag = currentArtifacts?.task_dag;
  const refs = (currentArtifacts?.uploaded_refs || []).map((name) =>
    `<img src="/api/projects/${currentProjectId}/files/assets/uploads/${encodeURIComponent(name)}" style="height:88px;border-radius:10px;border:1px solid var(--border);" />`
  ).join("");
  const clarifyItems = intent ? buildClarifyViewItems(intent) : [];
  const recDefaults = intent?.constraints?.recommended_defaults_zh || "";
  const aspectOpts = ["16:9", "9:16", "1:1", "4:3", "3:4"];
  const aspectSelectHtml = intent ? `
    <select id="in-aspect">
      ${aspectOpts.map((a) => `<option value="${a}" ${intent.aspect_ratio === a ? "selected" : ""}>${a}</option>`).join("")}
      ${!aspectOpts.includes(intent.aspect_ratio) ? `<option value="${escapeAttr(intent.aspect_ratio)}" selected>${escapeHtml(intent.aspect_ratio)}</option>` : ""}
    </select>
  ` : "";

  el.innerHTML = `
    <div class="panel">
      <h2>原始需求与上传参考图</h2>
      <p style="margin:0 0 10px;">${escapeHtml(currentProject.user_prompt)}</p>
      <div class="row" style="margin-top:0;">${refs || '<span class="muted small">无上传参考图</span>'}</div>
    </div>
    <div class="panel" style="margin-top:16px;">
      <h2>拍摄规格 (IntentSpec)</h2>
      ${intent ? `
        ${(clarifyItems.length || recDefaults) ? `
          <div class="spec-hints">
            ${clarifyItems.length ? `<strong>待导演确认问题（点选选项或输入自定义要求，批准闸门时自动提交）：</strong>
              ${clarifyItems.map((it, idx) => `
                <div class="clarify-item" data-question="${escapeAttr(it.question)}">
                  <div class="clarify-q">
                    <span>${idx + 1}. ${escapeHtml(it.question)}</span>
                    <span class="clarify-selected-tag">${it.answer ? `✓ 已选：${escapeHtml(it.answer)}` : "待选择"}</span>
                  </div>
                  <div class="choice-pills">
                    ${it.options.map((opt) => `<button type="button" class="choice-pill ${it.answer === opt ? "active" : ""}" data-val="${escapeAttr(opt)}">${escapeHtml(opt)}</button>`).join("")}
                  </div>
                  <input class="clarify-answer-input" type="text" value="${escapeAttr(it.answer)}" placeholder="点击上方选项，或在此直接输入你的要求" />
                </div>
              `).join("")}
            ` : ""}
            ${recDefaults ? `<div class="muted small" style="margin-top:10px;">默认建议：${escapeHtml(recDefaults)}</div>` : ""}
          </div>
        ` : ""}
        <div class="form-grid">
          <div><label class="field-label">片名</label><input id="in-title" value="${escapeAttr(intent.title)}" /></div>
          <div><label class="field-label">题材类型</label><input id="in-genre" value="${escapeAttr(intent.genre || "")}" /></div>
          <div><label class="field-label">画幅</label>${aspectSelectHtml}</div>
          <div><label class="field-label">目标秒数</label><input id="in-dur" type="number" min="5" max="300" value="${intent.target_duration_sec}" /></div>
          <div><label class="field-label">单镜秒数</label><input id="in-shot-sec" type="number" min="4" max="15" value="${intent.default_shot_sec || 5}" /></div>
          <div><label class="field-label">对白语言</label><select id="in-lang"><option value="zh" ${intent.language === "zh" ? "selected" : ""}>zh</option><option value="en" ${intent.language === "en" ? "selected" : ""}>en</option></select></div>
        </div>
        <label class="row small" style="margin-top:10px;">
          <input id="in-dialogue" type="checkbox" style="width:auto;" ${intent.spoken_dialogue_needed ? "checked" : ""} />
          <span>需要人物开口对白（spoken_dialogue_needed）</span>
        </label>
        <label class="field-label">画风与光线锚点</label>
        <input id="in-style" value="${escapeAttr(intent.visual_style)}" />
        <label class="field-label">可拍动作与剧情梗概</label>
        <textarea id="in-summary">${escapeHtml(intent.summary)}</textarea>
        <div class="row"><button id="btn-save-intent" class="secondary" type="button">保存规格与回答</button></div>
      ` : '<div class="muted small">模型正在分析需求，请稍候...</div>'}
    </div>
    <div class="panel" style="margin-top:16px;">
      <h2>剧本与规划 (script.md / TaskDAG)</h2>
      ${script ? `
        <textarea id="in-script">${escapeHtml(script)}</textarea>
        <div class="row">
          <button id="btn-save-script" class="secondary" type="button">保存剧本修改</button>
          <button id="btn-resplit-shots" class="secondary" type="button" ${currentProject?.is_running ? "disabled" : ""}>按当前剧本重新拆镜</button>
        </div>
      ` : `<pre>${escapeHtml(dag ? JSON.stringify(dag, null, 2) : "尚未生成剧本")}</pre>`}
    </div>
  `;

  autoResizeAll(el);

  el.querySelectorAll(".clarify-item").forEach((itemEl) => {
    const input = itemEl.querySelector(".clarify-answer-input");
    const pills = itemEl.querySelectorAll(".choice-pill");
    const badge = itemEl.querySelector(".clarify-selected-tag");
    const syncUI = (val) => {
      pills.forEach((p) => p.classList.toggle("active", p.dataset.val === val));
      if (badge) badge.textContent = val ? `✓ 已选：${val}` : "待选择";
    };
    pills.forEach((pill) => {
      pill.onclick = () => {
        const val = pill.dataset.val || "";
        if (input) input.value = val;
        syncUI(val);
      };
    });
    if (input) input.oninput = () => syncUI(input.value.trim());
  });

  if ($("btn-save-script")) {
    $("btn-save-script").onclick = async () => {
      try {
        await api(`/api/projects/${currentProjectId}/script`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script_md: $("in-script").value }),
        });
        showToast("剧本修改已保存", "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      }
    };
  }
  if ($("btn-resplit-shots")) {
    $("btn-resplit-shots").onclick = async () => {
      const btn = $("btn-resplit-shots");
      btn.disabled = true;
      btn.textContent = "拆镜中...";
      try {
        await api(`/api/projects/${currentProjectId}/script`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script_md: $("in-script").value }),
        });
        await api(`/api/projects/${currentProjectId}/plan-storyboard`, { method: "POST", body: "{}" });
        showToast("已按当前剧本重新拆解分镜", "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "按当前剧本重新拆镜";
      }
    };
  }
  if ($("btn-save-intent")) {
    $("btn-save-intent").onclick = async () => {
      try {
        await api(`/api/projects/${currentProjectId}/intent`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(collectSpecFormPayload()),
        });
        showToast("规格与选择已保存", "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      }
    };
  }
}

function assetRelPath(imagePath, fallbackRel) {
  if (!imagePath) return fallbackRel;
  const norm = String(imagePath).replace(/\\/g, "/");
  const idx = norm.lastIndexOf("/assets/");
  if (idx >= 0) return norm.slice(idx + 1);
  if (norm.startsWith("assets/")) return norm;
  return fallbackRel;
}

function renderAssetsTab() {
  const el = $("tab-assets");
  const bible = currentArtifacts?.asset_bible;
  if (!bible) {
    el.innerHTML = `<div class="panel muted">尚未生成资产圣经（AssetBible）。</div>`;
    return;
  }
  const items = [
    ...(bible.characters || []).map((c) => ({ ...c, _kind: "character", _kindLabel: "角色", _rel: assetRelPath(c.image_path, `assets/characters/${c.asset_id}.png`) })),
    ...(bible.scenes || []).map((s) => ({ ...s, _kind: "scene", _kindLabel: "场景", _rel: assetRelPath(s.image_path, `assets/scenes/${s.asset_id}.png`) })),
    ...(bible.props || []).map((p) => ({ ...p, _kind: "prop", _kindLabel: "重要道具", _rel: assetRelPath(p.image_path, `assets/props/${p.asset_id}.png`) })),
  ];
  el.innerHTML = `<div class="assets-grid">${items.map((a) => `
    <div class="card">
      <div class="panel-head">
        <strong>${escapeHtml(a.asset_id)} · ${escapeHtml(a.name)} <span class="pill">${a._kindLabel}</span></strong>
        <span class="pill ${a.status === "locked" || a.status === "qa_passed" ? "ok" : ""}">${a.status} ${a.qa_score != null ? `(${a.qa_score}分)` : ""}</span>
      </div>
      ${a.image_path ? `<img src="/api/projects/${currentProjectId}/files/${a._rel}?t=${Date.now()}" />` : `<div class="muted small">${a.status === "locked" ? "已锁定，暂无设定图（可点下方「重抽本资产」立即生成）" : "待生成设定图（运行资产定妆自动补齐，或点下方「重抽本资产」立即生成）"}</div>`}
      <div class="muted small">${escapeHtml(a.qa_notes || a.location_desc || a.description || "")}</div>
      <label class="field-label">生图提示词（可直接编辑后保存或重抽）</label>
      <textarea class="asset-prompt-input" data-kind="${a._kind}" data-id="${a.asset_id}">${escapeHtml(a.generation_prompt || "")}</textarea>
      <div class="row">
        <button class="secondary small-btn save-asset-prompt" data-kind="${a._kind}" data-id="${a.asset_id}" type="button">保存提示词</button>
        <button class="secondary small-btn reroll-asset" data-kind="${a._kind}" data-id="${a.asset_id}" type="button">重抽本资产</button>
        ${a.image_path ? `<button class="secondary small-btn inspect-asset-btn" data-id="${a.asset_id}" type="button" ${currentProject?.is_running ? "disabled" : ""}>🔍 VLM 评分质检</button>` : ""}
        ${a.image_path ? `<button class="secondary small-btn save-asset-lib" data-kind="${a._kind}" data-id="${a.asset_id}" data-rel="${escapeAttr(a._rel)}" data-name="${escapeAttr(a.name)}" data-prompt="${escapeAttr(a.generation_prompt || "")}" type="button">存入素材库</button>` : ""}
      </div>
    </div>
  `).join("")}</div>`;

  autoResizeAll(el);

  el.querySelectorAll(".save-asset-prompt").forEach((btn) => {
    btn.onclick = async () => {
      const card = btn.closest(".card");
      const genPrompt = card.querySelector(".asset-prompt-input")?.value || "";
      btn.disabled = true;
      try {
        await api(`/api/projects/${currentProjectId}/asset-bible`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind: btn.dataset.kind, asset_id: btn.dataset.id, generation_prompt: genPrompt }),
        });
        showToast(`已保存 ${btn.dataset.id} 提示词`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
      }
    };
  });

  el.querySelectorAll(".reroll-asset").forEach((btn) => {
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        await api(`/api/projects/${currentProjectId}/assets/reroll`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind: btn.dataset.kind, asset_id: btn.dataset.id }),
        });
        showToast(`已重抽 ${btn.dataset.id}`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
      }
    };
  });

  el.querySelectorAll(".inspect-asset-btn").forEach((btn) => {
    btn.onclick = async () => {
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "VLM 评分中...";
      try {
        const res = await api(`/api/projects/${currentProjectId}/assets/inspect`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ asset_id: btn.dataset.id }),
        });
        const first = (res.results || [])[0] || {};
        showToast(`${btn.dataset.id} 质检：${first.score ?? "-"}分（${first.passed ? "通过" : "建议重抽"}）`, first.passed ? "ok" : "error");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    };
  });

  el.querySelectorAll(".save-asset-lib").forEach((btn) => {
    btn.onclick = () => {
      if (window.saveToLibrary) {
        window.saveToLibrary({
          source_kind: "project_file",
          project_id: currentProjectId,
          rel_path: btn.dataset.rel,
          name: btn.dataset.name || btn.dataset.id,
          category: btn.dataset.kind === "scene" ? "scene" : (btn.dataset.kind === "prop" ? "prop" : "character"),
          prompt: btn.dataset.prompt || "",
        });
      }
    };
  });
}

function renderShotsTab() {
  const el = $("tab-shots");
  const sb = currentArtifacts?.storyboard;
  if (!sb?.shots?.length) {
    el.innerHTML = `<div class="panel muted">尚未生成分镜表（shots.json）。</div>`;
    return;
  }
  const bible = currentArtifacts?.asset_bible;
  const assetsList = [...(bible?.characters || []), ...(bible?.scenes || []), ...(bible?.props || [])];
  const isDirectMode = currentProject?.workflow_mode === "h3_direct";
  const isPromptsOnly = currentProject?.delivery_target === "prompts";
  const maxShotDur = isDirectMode ? 15 : 10;
  const assetsReady = !isPromptsOnly && !!(bible && assetsList.length > 0 && assetsList.every((a) => a.image_path || (isDirectMode && a.status === "locked")));
  const rerollDisabled = !assetsReady || !!currentProject?.is_running;
  const disabledReason = currentProject?.is_running
    ? "项目正在执行中，暂不可单独重抽"
    : (isPromptsOnly ? "当前为「仅剧本与提示词」模式；升级交付终点为分镜图/视频后可启用生成" : "请先完成并确认定妆资产后再单镜重抽");

  el.innerHTML = `
    ${!assetsReady ? `<div class="proj-banner gate" style="margin-top:0;margin-bottom:14px;">提示：${escapeHtml(disabledReason)}。你仍可自由编辑或使用「AI 按意见修改」完善所有分镜与 H3 提示词。</div>` : ""}
    <div class="shots-stack">${sb.shots.map((sh) => `
      <div class="card">
        <div class="panel-head">
          <strong>#${sh.shot_id} ${escapeHtml(sh.shot_title_zh)} · ${escapeHtml(sh.scene_id)}${(sh.props || []).length ? ` · 道具:${escapeHtml(sh.props.join(","))}` : ""} · ${sh.duration_sec}s (${sh.aligned_frames}f)</strong>
          <div class="row" style="margin-top:0;gap:6px;">
            ${sh.qa_score != null ? `<span class="pill ${sh.qa_score >= 7 ? "ok" : ""}">QA ${sh.qa_score}分</span>` : ""}
            <span class="pill ${sh.status === "rendered" ? "ok" : ""}">${sh.status} · ${sh.anchor_mode}</span>
          </div>
        </div>
        ${sh.qa_notes ? `<div class="muted small" style="margin-bottom:4px;">${escapeHtml(sh.qa_notes)}</div>` : ""}

        <div class="shot-card-body">
          <div class="shot-media-col">
            ${sh.keyframe_path ? `
              <div>
                <div class="panel-head" style="margin-bottom:4px;">
                  <span class="small muted">分镜首帧图</span>
                  <button type="button" class="secondary small-btn save-kf-lib" data-shot="${sh.shot_id}" data-title="${escapeAttr(sh.shot_title_zh)}" data-prompt="${escapeAttr(sh.keyframe_prompt || "")}">存入素材库</button>
                </div>
                <img src="/api/projects/${currentProjectId}/files/keyframes/shot_${String(sh.shot_id).padStart(2, "0")}.png?t=${Date.now()}" />
              </div>
            ` : ""}
            ${sh.clip_path ? `<div><div class="small muted" style="margin-bottom:4px;">渲染视频段</div><video controls src="/api/projects/${currentProjectId}/files/clips/shot_${String(sh.shot_id).padStart(2, "0")}.mp4?t=${Date.now()}"></video></div>` : `<div class="muted small" style="padding:18px 12px;border:1px dashed var(--border-strong);border-radius:10px;text-align:center;">${sh.anchor_mode === "ref_only" ? "纯 Ref2V 免首帧模式：将直接由参考图与提示词生成视频" : "待渲染分镜图 / 视频画面"}</div>`}

            <div class="form-grid" style="grid-template-columns:1fr;">
              <div>
                <label class="field-label">接力模式</label>
                <select class="shot-anchor-input">
                  <option value="keyframe" ${sh.anchor_mode === "keyframe" ? "selected" : ""}>keyframe (独立重绘首帧)</option>
                  <option value="prev_tail" ${sh.anchor_mode === "prev_tail" ? "selected" : ""}>prev_tail (承接上镜尾帧)</option>
                  <option value="ref_only" ${sh.anchor_mode === "ref_only" ? "selected" : ""}>ref_only (纯参考图直出，免首帧)</option>
                </select>
              </div>
              <div>
                <label class="field-label">秒数 (4~${maxShotDur})</label>
                <input class="shot-dur-input" type="number" min="4" max="${maxShotDur}" value="${sh.duration_sec}" />
              </div>
            </div>
          </div>

          <div class="shot-editor-col">
            <div class="shot-revise-box" style="margin-top:0;margin-bottom:8px;">
              <input class="shot-revise-input" type="text" placeholder="输入对这一镜的修改意见，AI 将同步改写中文分镜、分镜图提示词与英文 H3（例：改成平视缓推，抬手朝镜头挥手并微笑）" />
              <button class="shot-revise-btn small-btn" data-shot="${sh.shot_id}" type="button" ${currentProject?.is_running ? "disabled" : ""}>AI 按意见修改</button>
            </div>

            <div class="form-grid">
              <div>
                <label class="field-label">起势画面（人物姿态 + 环境位置）</label>
                <textarea class="shot-start-input">${escapeHtml(sh.start_state_zh || "")}</textarea>
              </div>
              <div>
                <label class="field-label">核心动作与表情变化</label>
                <textarea class="shot-action-input">${escapeHtml(sh.action_zh || "")}</textarea>
              </div>
            </div>
            <div class="form-grid">
              <div>
                <label class="field-label">落幅状态</label>
                <textarea class="shot-end-input">${escapeHtml(sh.end_state_zh || "")}</textarea>
              </div>
              <div>
                <label class="field-label">运镜方式与环境物理声</label>
                <textarea class="shot-cam-input">${escapeHtml(sh.camera_and_audio_zh || "")}</textarea>
              </div>
            </div>

            ${sh.anchor_mode === "keyframe" ? `
              <label class="field-label">分镜首帧图提示词 (keyframe_prompt，可直接编辑或用上方 AI 意见修改)</label>
              <textarea class="shot-kf-input">${escapeHtml(sh.keyframe_prompt || "")}</textarea>
            ` : ""}

            <details class="h3-raw-drawer">
              <summary>查看 / 手动编辑底层英文 H3 提示词（MiniMax 官方 6 段式 Ref2VA）</summary>
              <textarea class="shot-h3-input" rows="8">${escapeHtml(sh.h3_prompt || "")}</textarea>
            </details>

            <div class="row">
              <button class="secondary small-btn save-shot" data-shot="${sh.shot_id}" type="button">保存本镜修改</button>
              <button class="secondary small-btn rewrite-shot-h3" data-shot="${sh.shot_id}" type="button" ${currentProject?.is_running ? "disabled" : ""}>按当前中文重编英文 H3</button>
              ${(sh.clip_path || sh.keyframe_path) ? `<button class="secondary small-btn inspect-shot-btn" data-shot="${sh.shot_id}" type="button" ${currentProject?.is_running ? "disabled" : ""}>🔍 VLM 评分质检</button>` : ""}
              ${sh.anchor_mode === "keyframe" ? `<button class="secondary small-btn reroll-kf" data-shot="${sh.shot_id}" type="button" ${rerollDisabled ? `disabled title="${escapeAttr(disabledReason)}"` : ""}>重抽首帧图</button>` : ""}
              <button class="secondary small-btn reroll-shot" data-shot="${sh.shot_id}" type="button" ${rerollDisabled ? `disabled title="${escapeAttr(disabledReason)}"` : ""}>单镜重抽视频</button>
            </div>
          </div>
        </div>
      </div>
    `).join("")}</div>`;

  autoResizeAll(el);

  function collectShotPayload(card, includeH3 = true) {
    const body = {
      anchor_mode: card.querySelector(".shot-anchor-input")?.value,
      duration_sec: Number(card.querySelector(".shot-dur-input")?.value) || 5,
      start_state_zh: card.querySelector(".shot-start-input")?.value || "",
      action_zh: card.querySelector(".shot-action-input")?.value || "",
      end_state_zh: card.querySelector(".shot-end-input")?.value || "",
      camera_and_audio_zh: card.querySelector(".shot-cam-input")?.value || "",
    };
    if (includeH3) body.h3_prompt = card.querySelector(".shot-h3-input")?.value || "";
    const kfEl = card.querySelector(".shot-kf-input");
    if (kfEl) body.keyframe_prompt = kfEl.value;
    return body;
  }

  el.querySelectorAll(".save-kf-lib").forEach((btn) => {
    btn.onclick = () => {
      const sid = String(btn.dataset.shot).padStart(2, "0");
      if (window.saveToLibrary) {
        window.saveToLibrary({
          source_kind: "project_file",
          project_id: currentProjectId,
          rel_path: `keyframes/shot_${sid}.png`,
          name: `${btn.dataset.title || "shot"}_${sid}`,
          category: "scene",
          prompt: btn.dataset.prompt || "",
        });
      }
    };
  });

  el.querySelectorAll(".shot-revise-btn").forEach((btn) => {
    btn.onclick = async () => {
      const card = btn.closest(".card");
      const fb = (card.querySelector(".shot-revise-input")?.value || "").trim();
      if (!fb) return showToast("请先输入修改意见", "error");
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "AI 修改中...";
      try {
        await api(`/api/projects/${currentProjectId}/shots/${btn.dataset.shot}/revise`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...collectShotPayload(card, false), feedback: fb }),
        });
        showToast(`AI 已按意见更新第 #${btn.dataset.shot} 镜提示词`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    };
  });

  el.querySelectorAll(".save-shot").forEach((btn) => {
    btn.onclick = async () => {
      const card = btn.closest(".card");
      btn.disabled = true;
      try {
        await api(`/api/projects/${currentProjectId}/shots/${btn.dataset.shot}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(collectShotPayload(card, true)),
        });
        showToast(`已保存第 #${btn.dataset.shot} 镜修改`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
      }
    };
  });

  el.querySelectorAll(".rewrite-shot-h3").forEach((btn) => {
    btn.onclick = async () => {
      const card = btn.closest(".card");
      const origText = btn.textContent;
      btn.disabled = true;
      btn.textContent = "重编中...";
      try {
        await api(`/api/projects/${currentProjectId}/shots/${btn.dataset.shot}/rewrite-h3`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(collectShotPayload(card, false)),
        });
        showToast(`已按中文重编第 #${btn.dataset.shot} 镜英文 H3`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = origText;
      }
    };
  });

  el.querySelectorAll(".inspect-shot-btn").forEach((btn) => {
    btn.onclick = async () => {
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "VLM 质检中...";
      try {
        const res = await api(`/api/projects/${currentProjectId}/shots/${btn.dataset.shot}/inspect`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target: "auto" }),
        });
        showToast(`第 #${btn.dataset.shot} 镜质检：${res.score ?? "-"}分（${res.passed ? "通过" : "建议优化"}）`, res.passed ? "ok" : "error");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    };
  });

  el.querySelectorAll(".reroll-kf").forEach((btn) => {
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        await api(`/api/projects/${currentProjectId}/assets/reroll`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind: "keyframe", shot_id: Number(btn.dataset.shot) }),
        });
        showToast(`第 #${btn.dataset.shot} 镜首帧图已重抽`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
      }
    };
  });

  el.querySelectorAll(".reroll-shot").forEach((btn) => {
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        await api(`/api/projects/${currentProjectId}/shots/${btn.dataset.shot}/reroll`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reassemble: true }),
        });
        showToast(`第 #${btn.dataset.shot} 镜视频已重抽并重合成`, "ok");
        await reloadCurrentProject(true);
      } catch (e) {
        showToast(e.message, "error");
      } finally {
        btn.disabled = false;
      }
    };
  });
}

function renderFinalTab() {
  const el = $("tab-final");
  const hasFinal = currentProject?.artifacts?.final_video;
  const videoUrl = `/api/projects/${currentProjectId}/files/final/final_merged.mp4?t=${Date.now()}`;
  const srtUrl = `/api/projects/${currentProjectId}/files/final/subtitles.srt`;
  el.innerHTML = `
    <div class="panel">
      <div class="panel-head">
        <h2>成片预览与导出</h2>
        <div class="row" style="margin-top:0;">
          <button id="btn-assemble" class="secondary" type="button">重新 FFmpeg 合成</button>
          ${hasFinal ? `<a href="${videoUrl}" download="final_merged.mp4"><button type="button">下载成片 MP4</button></a>` : ""}
          ${hasFinal ? `<a href="${srtUrl}" download="subtitles.srt"><button class="secondary" type="button">下载字幕 SRT</button></a>` : ""}
        </div>
      </div>
      ${hasFinal ? `<video class="final-video" controls src="${videoUrl}"></video>` : '<div class="muted">尚未合成最终成片，请先完成视频渲染与拼接。</div>'}
    </div>
  `;
  $("btn-assemble").onclick = async () => {
    $("btn-assemble").disabled = true;
    try {
      await api(`/api/projects/${currentProjectId}/assemble`, { method: "POST", body: "{}" });
      showToast("FFmpeg 成片重新合成完成", "ok");
      await reloadCurrentProject(true);
    } catch (e) {
      showToast(e.message, "error");
    } finally {
      $("btn-assemble").disabled = false;
    }
  };
}

function renderPendingRefs() {
  const box = $("new-refs-preview");
  if (!box) return;
  if (!pendingUploads.length && !pendingLibraryAssets.length) {
    box.innerHTML = "";
    return;
  }
  const libHtml = pendingLibraryAssets.map((a, idx) => `
    <div class="ref-chip">
      <img src="/api/library/${a.asset_id}/file" alt="${escapeAttr(a.name)}" />
      <span>素材库 · ${escapeHtml(a.name)}</span>
      <button type="button" class="ref-chip-remove" data-rm="lib:${idx}" title="移除">×</button>
    </div>
  `).join("");
  const upHtml = pendingUploads.map((item, idx) => `
    <div class="ref-chip">
      <img src="${item.data_url}" alt="${escapeAttr(item.filename)}" />
      <span>${escapeHtml(item.filename)}</span>
      <button type="button" class="ref-chip-remove" data-rm="up:${idx}" title="移除">×</button>
    </div>
  `).join("");
  box.innerHTML = libHtml + upHtml;
  box.querySelectorAll(".ref-chip-remove").forEach((btn) => {
    btn.onclick = () => {
      const tag = btn.dataset.rm || "";
      if (tag.startsWith("lib:")) pendingLibraryAssets.splice(Number(tag.slice(4)), 1);
      else if (tag.startsWith("up:")) pendingUploads.splice(Number(tag.slice(3)), 1);
      renderPendingRefs();
    };
  });
}

async function addFilesToPending(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  const used = pendingUploads.length + pendingLibraryAssets.length;
  const room = Math.max(0, 9 - used);
  const loaded = await Promise.all(files.slice(0, room).map((f) => new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ filename: f.name, data_url: reader.result });
    reader.readAsDataURL(f);
  })));
  pendingUploads = pendingUploads.concat(loaded);
  renderPendingRefs();
}

$("new-refs").onchange = async (e) => {
  await addFilesToPending(e.target.files);
  $("new-refs").value = "";
};

if ($("btn-pick-lib-for-film")) {
  $("btn-pick-lib-for-film").onclick = () => {
    if (window.openLibraryPicker) {
      window.openLibraryPicker((asset) => {
        if (!pendingLibraryAssets.some((x) => x.asset_id === asset.asset_id)) {
          pendingLibraryAssets.push({ asset_id: asset.asset_id, name: asset.name });
        }
        renderPendingRefs();
      });
    }
  };
}

const dropzone = $("composer-dropzone");
if (dropzone) {
  dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add("dragover"); };
  dropzone.ondragleave = () => dropzone.classList.remove("dragover");
  dropzone.ondrop = async (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    await addFilesToPending(e.dataTransfer?.files);
  };
}

document.querySelectorAll(".studio-nav-btn").forEach((btn) => {
  btn.onclick = () => switchStudio(btn.dataset.studio || "film");
});

document.querySelectorAll(".welcome-preset-pill").forEach((btn) => {
  btn.onclick = () => {
    if ($("new-workflow-mode") && btn.dataset.wf) $("new-workflow-mode").value = btn.dataset.wf;
    if ($("new-delivery-target") && btn.dataset.dt) $("new-delivery-target").value = btn.dataset.dt;
    syncWelcomePresetPills();
  };
});
$("new-workflow-mode")?.addEventListener("change", syncWelcomePresetPills);
$("new-delivery-target")?.addEventListener("change", syncWelcomePresetPills);

$("btn-new-project").onclick = () => switchStudio("film", { forceWelcome: true });
$("btn-theme").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("btn-open-settings").onclick = () => $("settings-modal").classList.remove("hidden");
$("btn-close-settings").onclick = () => $("settings-modal").classList.add("hidden");
$("settings-modal").onclick = (e) => { if (e.target === $("settings-modal")) $("settings-modal").classList.add("hidden"); };
$("btn-toggle-logs").onclick = () => $("log-drawer").classList.toggle("hidden");
$("btn-close-logs").onclick = () => $("log-drawer").classList.add("hidden");

$("btn-create").onclick = async () => {
  const prompt = $("new-prompt").value.trim();
  if (!prompt) return showToast("请输入创意需求", "error");
  const btn = $("btn-create");
  if (btn.disabled) return;
  btn.disabled = true;
  const origText = btn.textContent;
  btn.textContent = "创建并启动中...";
  try {
    const created = await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_prompt: prompt,
        run_mode: $("new-mode").value,
        workflow_mode: $("new-workflow-mode")?.value || "standard",
        delivery_target: $("new-delivery-target")?.value || "video",
        library_asset_ids: pendingLibraryAssets.map((a) => a.asset_id),
        ref_images: pendingUploads,
      }),
    });
    $("new-prompt").value = "";
    pendingUploads = [];
    pendingLibraryAssets = [];
    renderPendingRefs();
    await selectProject(created.project_id);
    await api(`/api/projects/${created.project_id}/run`, { method: "POST" });
    showToast("项目已创建并自动开始执行", "ok");
    await reloadCurrentProject(true);
  } catch (e) {
    showToast(e.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
};

$("btn-refresh").onclick = () => { refreshHeader(); refreshProjects(); };

$("proj-workflow-mode").onchange = async () => {
  if (!currentProjectId) return;
  try {
    await api(`/api/projects/${currentProjectId}/workflow-mode`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workflow_mode: $("proj-workflow-mode").value }),
    });
    showToast(`已切换为：${WORKFLOW_MODE_LABELS[$("proj-workflow-mode").value] || $("proj-workflow-mode").value}`, "ok");
    await reloadCurrentProject(true);
    await refreshProjects();
  } catch (e) {
    showToast(e.message, "error");
    renderProjectHeader();
  }
};

$("proj-delivery-target").onchange = async () => {
  if (!currentProjectId) return;
  const nextVal = $("proj-delivery-target").value;
  try {
    await api(`/api/projects/${currentProjectId}/delivery-target`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ delivery_target: nextVal }),
    });
    showToast(`交付终点已调整为：${DELIVERY_TARGET_LABELS[nextVal] || nextVal}（可点击「启动 / 断点续跑」继续生成）`, "ok");
    await reloadCurrentProject(true);
    await refreshProjects();
  } catch (e) {
    showToast(e.message, "error");
    renderProjectHeader();
  }
};

$("btn-run").onclick = async () => {
  try {
    await api(`/api/projects/${currentProjectId}/run`, { method: "POST" });
    showToast("已触发执行流水线", "ok");
    await reloadCurrentProject(true);
  } catch (e) {
    showToast(e.message, "error");
  }
};

async function triggerGlobalRollback(autoResume) {
  if (!currentProjectId) return;
  const targetStage = $("rollback-stage-select").value;
  const reason = ($("rollback-reason-input")?.value || "").trim();
  try {
    await api(`/api/projects/${currentProjectId}/rollback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_stage: targetStage,
        reason,
        reset_artifacts: true,
        resume: autoResume,
      }),
    });
    if ($("rollback-reason-input")) $("rollback-reason-input").value = "";
    showToast(autoResume ? `已回退至 ${STAGE_LABELS[targetStage] || targetStage} 并开始重跑` : `已回退至 ${STAGE_LABELS[targetStage] || targetStage}`, "ok");
    await reloadCurrentProject(true);
    await refreshProjects();
  } catch (e) {
    showToast(e.message, "error");
  }
}

$("btn-rollback-rerun").onclick = () => triggerGlobalRollback(true);
$("btn-rollback-only").onclick = () => triggerGlobalRollback(false);

$("btn-approve").onclick = async () => {
  try {
    if (currentProject?.active_gate === "GATE_INTENT" && $("in-title")) {
      await api(`/api/projects/${currentProjectId}/intent`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectSpecFormPayload()),
      });
    }
    const feedback = ($("gate-feedback")?.value || "").trim();
    await api(`/api/projects/${currentProjectId}/gate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "approve", feedback, resume: true }),
    });
    if ($("gate-feedback")) $("gate-feedback").value = "";
    showToast("已批准并继续执行下一步", "ok");
    await reloadCurrentProject(true);
  } catch (e) {
    showToast(e.message, "error");
  }
};

$("btn-reject").onclick = async () => {
  try {
    const feedback = ($("gate-feedback")?.value || "").trim();
    await api(`/api/projects/${currentProjectId}/gate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "reject",
        rollback_to: $("rollback-target").value,
        feedback,
        resume: true,
      }),
    });
    if ($("gate-feedback")) $("gate-feedback").value = "";
    showToast("已驳回并带着你的意见重跑", "ok");
    await reloadCurrentProject(true);
  } catch (e) {
    showToast(e.message, "error");
  }
};

document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.onclick = () => {
    activeTab = tabBtn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === tabBtn));
    renderCurrentTab();
  };
});

function applyVlmPresetFields(presetName) {
  const presets = cachedVlmConfig?.presets || {};
  const p = presets[presetName] || {};
  $("vlm-base-url").value = p.base_url || (presetName === "local" ? "http://127.0.0.1:11435/v1" : "https://api.openai.com/v1");
  $("vlm-model").value = p.model || (presetName === "local" ? "local-vlm" : "gpt-4o");
  $("vlm-rf-mode").value = p.response_format_mode || (presetName === "local" ? "json_schema" : "json_object");
  $("vlm-temp").value = p.temperature != null ? p.temperature : 0.55;
  $("vlm-vision").checked = p.supports_vision !== false;
  $("vlm-thinking").checked = !!p.enable_thinking;
  $("vlm-api-key").value = "";
  $("vlm-api-key").placeholder = p.has_api_key ? "已保存密钥（留空保持不变）" : "填写 API Key（本地模型留空）";
}

async function loadVlmConfig() {
  try {
    const cfg = await api("/api/vlm");
    cachedVlmConfig = cfg;
    const presetSel = $("vlm-preset");
    const active = cfg.active_preset || (cfg.mode === "remote" ? "remote_openai" : "local");
    if (!Array.from(presetSel.options).some((o) => o.value === active)) {
      const opt = document.createElement("option");
      opt.value = active;
      opt.textContent = active;
      presetSel.appendChild(opt);
    }
    presetSel.value = active;
    $("vlm-base-url").value = cfg.base_url || "";
    $("vlm-model").value = cfg.model || "";
    $("vlm-rf-mode").value = cfg.response_format_mode || "json_schema";
    $("vlm-temp").value = cfg.temperature != null ? cfg.temperature : 0.55;
    $("vlm-vision").checked = cfg.supports_vision !== false;
    $("vlm-thinking").checked = !!cfg.enable_thinking;
    $("vlm-direct-short").checked = cfg.short_film_direct_plan !== false;
    if ($("vlm-director-memory")) $("vlm-director-memory").checked = cfg.enable_director_memory !== false;
    if ($("vlm-keyframe-qa")) $("vlm-keyframe-qa").checked = cfg.enable_keyframe_qa !== false;
    if ($("vlm-tail-continuity")) $("vlm-tail-continuity").checked = cfg.enable_tail_continuity !== false;
    if ($("vlm-clip-qa")) $("vlm-clip-qa").checked = cfg.enable_clip_qa !== false;
    if ($("vlm-image-studio-qa")) $("vlm-image-studio-qa").checked = cfg.enable_image_studio_qa !== false;
    if ($("vlm-max-direct-sec")) {
      $("vlm-max-direct-sec").value = cfg.max_direct_clip_sec != null ? cfg.max_direct_clip_sec : 10;
    }
    $("vlm-api-key").value = "";
    $("vlm-api-key").placeholder = cfg.has_api_key ? "已保存密钥（留空保持不变）" : "填写 API Key（本地模型留空）";
    $("vlm-mode-badge").textContent = `${cfg.mode === "remote" ? "外接" : "本地"} · ${cfg.model || "-"}`;
  } catch (err) {
    appendLog(`加载模型配置失败: ${err.message}`);
  }
}

$("vlm-preset").onchange = () => applyVlmPresetFields($("vlm-preset").value);

$("btn-save-vlm").onclick = async () => {
  const btn = $("btn-save-vlm");
  btn.disabled = true;
  try {
    const preset = $("vlm-preset").value;
    const mode = preset === "local" ? "local" : "remote";
    const tempVal = Number($("vlm-temp").value);
    const maxDirectVal = Number($("vlm-max-direct-sec")?.value);
    const body = {
      active_preset: preset,
      mode,
      base_url: $("vlm-base-url").value.trim(),
      model: $("vlm-model").value.trim(),
      response_format_mode: $("vlm-rf-mode").value,
      temperature: Number.isFinite(tempVal) ? tempVal : 0.55,
      supports_vision: $("vlm-vision").checked,
      enable_thinking: $("vlm-thinking").checked,
      short_film_direct_plan: $("vlm-direct-short").checked,
      enable_director_memory: $("vlm-director-memory") ? $("vlm-director-memory").checked : true,
      enable_keyframe_qa: $("vlm-keyframe-qa") ? $("vlm-keyframe-qa").checked : true,
      enable_tail_continuity: $("vlm-tail-continuity") ? $("vlm-tail-continuity").checked : true,
      enable_clip_qa: $("vlm-clip-qa") ? $("vlm-clip-qa").checked : true,
      enable_image_studio_qa: $("vlm-image-studio-qa") ? $("vlm-image-studio-qa").checked : true,
      max_direct_clip_sec: Number.isFinite(maxDirectVal) ? maxDirectVal : 10,
    };
    const keyVal = $("vlm-api-key").value.trim();
    if (keyVal) body.api_key = keyVal;
    const updated = await api("/api/vlm", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    cachedVlmConfig = updated;
    $("vlm-api-key").value = "";
    $("vlm-test-status").textContent = `已保存并生效：${updated.mode === "remote" ? "外接" : "本地"} / ${updated.model}`;
    showToast("模型配置已保存生效", "ok");
    await loadVlmConfig();
    await refreshHeader();
  } catch (e) {
    $("vlm-test-status").textContent = `保存失败：${e.message}`;
  } finally {
    btn.disabled = false;
  }
};

$("btn-test-vlm").onclick = async () => {
  const btn = $("btn-test-vlm");
  btn.disabled = true;
  $("vlm-test-status").textContent = "正在测试连通性（若切本地模式将拉起 llama-server）...";
  try {
    const res = await api("/api/vlm/test", { method: "POST" });
    $("vlm-test-status").textContent = `连通成功：${res.mode} / ${res.model}（耗时 ${res.latency_ms} ms）`;
    await refreshHeader();
  } catch (e) {
    $("vlm-test-status").textContent = `测试失败：${e.message}`;
  } finally {
    btn.disabled = false;
  }
};

applyTheme(localStorage.getItem("film_studio_theme") || "light");
autoResizeAll(document);
loadVlmConfig();
refreshHeader();
refreshProjects();
setInterval(refreshHeader, 5000);

function renderCopilotDrawer() {
  const mem = currentArtifacts?.director_memory || { user_preferences: [], style_rules: [], continuity_notes: {}, chat_history: [] };
  const chipsEl = $("copilot-memory-chips");
  const msgEl = $("copilot-messages");
  if (!chipsEl || !msgEl) return;

  const chipItems = [
    ...(mem.user_preferences || []).map((t) => ({ kind: "偏好", key: t, text: t })),
    ...(mem.style_rules || []).map((t) => ({ kind: "画风", key: t, text: t })),
    ...Object.entries(mem.continuity_notes || {}).map(([k, v]) => ({ kind: k, key: k, text: `${k}: ${v}` })),
  ];
  chipsEl.innerHTML = chipItems.length
    ? chipItems.map((it) => `
      <span class="copilot-mem-chip" title="${escapeAttr(it.text)}">
        <span>${escapeHtml(it.text.slice(0, 68))}</span>
        <button type="button" class="copilot-del-note" data-note="${escapeAttr(it.key)}" title="移除该条记忆">×</button>
      </span>
    `).join("")
    : `<span class="muted">暂无记忆条目；你在闸门、回退、单镜修改或副手对话里提的要求会自动记在这里。</span>`;

  chipsEl.querySelectorAll(".copilot-del-note").forEach((btn) => {
    btn.onclick = async () => {
      if (!currentProjectId) return;
      try {
        const res = await api(`/api/projects/${currentProjectId}/copilot/memory?scope=note&note=${encodeURIComponent(btn.dataset.note || "")}`, { method: "DELETE" });
        if (currentArtifacts) currentArtifacts.director_memory = res.memory;
        renderProjectHeader();
        renderCopilotDrawer();
      } catch (e) {
        showToast(e.message, "error");
      }
    };
  });

  const hist = mem.chat_history || [];
  msgEl.innerHTML = hist.length
    ? hist.map((m) => `
      <div class="copilot-msg ${m.role === "user" ? "user" : "assistant"}">
        <div>${escapeHtml(m.content)}</div>
        ${(m.actions_summary || []).length ? `
          <div class="copilot-actions-row">
            ${m.actions_summary.map((a) => `<span class="copilot-action-pill">✓ ${escapeHtml(a)}</span>`).join("")}
          </div>
        ` : ""}
      </div>
    `).join("")
    : `<div class="muted small" style="padding:12px 4px;">我是本项目的全程 AI 导演副手，已同步读取意图规格、剧本、资产圣经、全部分镜及当前记忆。\n\n你可以直接让我批量改多条分镜、统一运镜偏好，或在提到「第N镜」时自动看该镜画面给建议。</div>`;
  msgEl.scrollTop = msgEl.scrollHeight;
}

async function sendCopilotMessage() {
  if (!currentProjectId) return showToast("请先打开一个项目", "error");
  const input = $("copilot-input");
  const btn = $("btn-copilot-send");
  const msg = (input?.value || "").trim();
  if (!msg) return showToast("请输入给 AI 导演副手的指令", "error");
  if (btn.disabled) return;
  btn.disabled = true;
  const orig = btn.textContent;
  btn.textContent = "思考与改稿中...";
  try {
    const res = await api(`/api/projects/${currentProjectId}/copilot/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });
    if (input) input.value = "";
    if (currentArtifacts) currentArtifacts.director_memory = res.memory;
    if ((res.updated_shots || []).length || (res.updated_assets || []).length || res.script_updated) {
      await reloadCurrentProject(true);
      showToast(`副手已同步更新：${(res.actions_summary || []).join("；") || "完成"}`, "ok");
    } else {
      renderProjectHeader();
    }
    renderCopilotDrawer();
  } catch (e) {
    showToast(e.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

$("btn-toggle-copilot")?.addEventListener("click", async () => {
  if (!currentProjectId) return showToast("请先选择或创建一个项目", "error");
  const drawer = $("copilot-drawer");
  if (!drawer) return;
  const willOpen = drawer.classList.contains("hidden");
  drawer.classList.toggle("hidden", !willOpen);
  if (willOpen) {
    try {
      const res = await api(`/api/projects/${currentProjectId}/copilot`);
      if (currentArtifacts) currentArtifacts.director_memory = res.memory;
    } catch (_) {}
    renderCopilotDrawer();
  }
});
$("btn-close-copilot")?.addEventListener("click", () => $("copilot-drawer")?.classList.add("hidden"));
$("btn-clear-copilot")?.addEventListener("click", async () => {
  if (!currentProjectId) return;
  try {
    const res = await api(`/api/projects/${currentProjectId}/copilot/memory?scope=chat`, { method: "DELETE" });
    if (currentArtifacts) currentArtifacts.director_memory = res.memory;
    renderCopilotDrawer();
    showToast("已清空副手对话记录（已记住的偏好规则仍保留）", "ok");
  } catch (e) {
    showToast(e.message, "error");
  }
});
document.querySelectorAll(".copilot-quick-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    if ($("copilot-input")) {
      $("copilot-input").value = btn.dataset.msg || "";
      $("copilot-input").focus();
    }
  });
});
$("btn-copilot-send")?.addEventListener("click", sendCopilotMessage);
$("copilot-input")?.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    sendCopilotMessage();
  }
});
