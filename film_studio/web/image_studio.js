/* Standalone Image Studio with 4 dedicated sub-UIs & backend capability enforcement */
(function () {
  const MODES = [
    { key: "t2i", label: "自由文生图", sub: "纯文字出图 · Qwen2.1 / MOSS" },
    { key: "character_ref", label: "角色参考定妆", sub: "单人参考图 · 仅 Qwen2.1" },
    { key: "multi_fusion", label: "多图融合", sub: "图1..图4 合成 · 仅 Qwen2.1" },
    { key: "edit", label: "基于成图改图", sub: "原图局部精修 · 仅 Qwen2.1" },
  ];

  const CHAR_PRESETS = [
    "保持原脸部五官与发型细节，正面半身定妆照，干净柔光浅灰背景，双手自然垂落看镜头",
    "保持原角色服装配饰一致，全身站姿定妆照，正面平视视角，柔和漫射棚拍光线",
    "保持原人物脸型与发型一致，换装为日常都市风衣造型，中景平视，自然日光",
    "保持原人物外观一致，特写面部表情与眼神，微笑微侧头看向镜头，柔和侧逆光",
  ];

  const FUSION_PRESETS = [
    "将图1角色自然置于图2场景中央，保持图1五官服装和图2空间光照完全一致，中景平视",
    "图1角色坐在图2房间桌旁看向镜头，右侧柔和窗光照亮轮廓，地面出现自然投影",
  ];

  const DEFAULT_NEG = "watermark, text, logo, blurry, extra limbs, deformed hands";

  function makeModeState(defaults) {
    return {
      aspect_ratio: "3:4",
      backend: "qwen21",
      seed: "",
      user_idea: "",
      prompt: "",
      negative_prompt: DEFAULT_NEG,
      notes_zh: "",
      refs: [], // [{ kind: 'lib'|'upload'|'history', asset_id?, item_id?, filename, name, previewUrl, roleLabel? }]
      ...defaults,
    };
  }

  let activeMode = "t2i";
  let historyFilter = "all";
  let capabilitiesLoaded = false;
  let backendCapabilities = {
    qwen21: { type: "qwen21", supports_ref_images: true, max_ref_images: 4, supported_tasks: ["t2i", "character_ref", "multi_fusion", "edit"] },
    moss: { type: "moss", supports_ref_images: false, max_ref_images: 0, supported_tasks: ["t2i"] },
  };

  const modeStates = {
    t2i: makeModeState({ aspect_ratio: "16:9", backend: "moss" }),
    character_ref: makeModeState({ aspect_ratio: "3:4", backend: "qwen21" }),
    multi_fusion: makeModeState({ aspect_ratio: "16:9", backend: "qwen21" }),
    edit: makeModeState({ aspect_ratio: "3:4", backend: "qwen21", feedback: "" }),
  };

  function B() {
    return window.StudioBridge;
  }

  async function ensureCapabilitiesLoaded() {
    if (capabilitiesLoaded) return;
    try {
      const data = await B().api("/api/backends");
      const caps = data?.image?.capabilities;
      if (caps && Object.keys(caps).length) {
        backendCapabilities = caps;
      } else {
        const presets = data?.image?.presets || {};
        const derived = {};
        for (const [name, btype] of Object.entries(presets)) {
          const isMoss = String(btype).toLowerCase() === "moss" || name.toLowerCase() === "moss";
          derived[name] = {
            type: btype,
            supports_ref_images: !isMoss,
            max_ref_images: isMoss ? 0 : 4,
            supported_tasks: isMoss ? ["t2i"] : ["t2i", "character_ref", "multi_fusion", "edit"],
          };
        }
        if (Object.keys(derived).length) backendCapabilities = derived;
      }
      capabilitiesLoaded = true;
    } catch (_) {}
  }

  function eligibleBackends(mode) {
    const entries = Object.entries(backendCapabilities);
    if (mode === "t2i") {
      const list = entries.filter(([, c]) => (c.supported_tasks || ["t2i"]).includes("t2i")).map(([n]) => n);
      return list.length ? list : entries.map(([n]) => n);
    }
    const list = entries.filter(([, c]) => c.supports_ref_images).map(([n]) => n);
    return list.length ? list : ["qwen21"];
  }

  function backendOptionLabel(name) {
    const cap = backendCapabilities[name] || {};
    if (!cap.supports_ref_images) return `${name}（纯文生图 · 仅 T2I）`;
    return `${name}（支持参考图与融合）`;
  }

  function ensureValidBackend(mode) {
    const allowed = eligibleBackends(mode);
    if (!allowed.includes(modeStates[mode].backend)) {
      modeStates[mode].backend = allowed[0];
    }
    return allowed;
  }

  function snapshotActiveInputs() {
    const st = modeStates[activeMode];
    const elBackend = document.getElementById("is-backend");
    const elAspect = document.getElementById("is-aspect");
    const elSeed = document.getElementById("is-seed");
    const elIdea = document.getElementById("is-user-idea");
    const elPrompt = document.getElementById("is-prompt");
    const elNeg = document.getElementById("is-neg-prompt");
    const elFb = document.getElementById("is-edit-feedback");
    if (elBackend) st.backend = elBackend.value;
    if (elAspect) st.aspect_ratio = elAspect.value;
    if (elSeed) st.seed = elSeed.value;
    if (elIdea) st.user_idea = elIdea.value;
    if (elPrompt) st.prompt = elPrompt.value;
    if (elNeg) st.negative_prompt = elNeg.value;
    if (elFb && activeMode === "edit") st.feedback = elFb.value;
  }

  function sharedControlsHtml(mode) {
    const st = modeStates[mode];
    const allowed = ensureValidBackend(mode);
    const aspectOpts = ["3:4", "16:9", "9:16", "1:1", "4:3"];
    return `
      <div class="form-grid" style="margin-top:8px;">
        <div>
          <label class="field-label">出图后端</label>
          <select id="is-backend">
            ${allowed.map((b) => `<option value="${B().escapeAttr(b)}" ${st.backend === b ? "selected" : ""}>${B().escapeHtml(backendOptionLabel(b))}</option>`).join("")}
          </select>
        </div>
        <div>
          <label class="field-label">画幅比例</label>
          <select id="is-aspect">
            ${aspectOpts.map((a) => `<option value="${a}" ${st.aspect_ratio === a ? "selected" : ""}>${a}</option>`).join("")}
          </select>
        </div>
        <div>
          <label class="field-label">随机种子 (Seed，留空随机)</label>
          <input id="is-seed" type="number" value="${B().escapeAttr(st.seed)}" placeholder="留空自动随机" />
        </div>
      </div>
    `;
  }

  function promptEditorsHtml(mode, ideaLabel, ideaPlaceholder, polishLabel, genLabel) {
    const st = modeStates[mode];
    return `
      ${mode === "edit" ? `
        <label class="field-label">修改意见（写明要改什么动作、角度、光照或服装细节）</label>
        <textarea id="is-edit-feedback" placeholder="例如：保持人物脸部和服装不变，改为平视中景微笑，右手抬起看向镜头，背景换成暖色夕阳">${B().escapeHtml(st.feedback || "")}</textarea>
      ` : `
        <label class="field-label">${ideaLabel}</label>
        <textarea id="is-user-idea" placeholder="${B().escapeAttr(ideaPlaceholder)}">${B().escapeHtml(st.user_idea)}</textarea>
      `}

      <div class="row">
        <button id="is-polish-btn" class="secondary" type="button">${polishLabel}</button>
        ${st.notes_zh ? `<span class="small muted">${B().escapeHtml(st.notes_zh)}</span>` : ""}
      </div>

      <label class="field-label">最终生图提示词 (Prompt，可直接手动修改)</label>
      <textarea id="is-prompt" placeholder="可直接输入中/英文视觉描述（含动作、景别视角、环境光线、面部表情），或先点上方 AI 润色...">${B().escapeHtml(st.prompt)}</textarea>

      <details class="h3-raw-drawer">
        <summary>展开编辑负面提示词 (Negative Prompt)</summary>
        <textarea id="is-neg-prompt" style="margin-top:6px;">${B().escapeHtml(st.negative_prompt)}</textarea>
      </details>

      <div class="row">
        <button id="is-generate-btn" type="button">${genLabel}</button>
      </div>
    `;
  }

  function renderT2ISubUI() {
    return `
      <div class="is-backend-hint">自由文生图（无参考图）：支持 Qwen2.1 与 MOSS-Image 全部纯文生图模型</div>
      ${sharedControlsHtml("t2i")}
      ${promptEditorsHtml(
        "t2i",
        "画面构想（写清人物/场景、动作姿态、景别机位、光线环境与表情）",
        "例如：清晨薄雾竹林石阶上，穿素白汉服的女子持伞背身缓步上行后微侧回头看镜头，平视中景，柔和散射晨光...",
        "✨ AI 润色文生图提示词",
        "开始文生图"
      )}
    `;
  }

  function renderCharRefSubUI() {
    const st = modeStates.character_ref;
    const ref = st.refs[0] || null;
    return `
      <div class="is-backend-hint">角色参考定妆：已自动锁定支持参考图的后端（如 Qwen2.1；MOSS 不支持参考图已隐藏）</div>
      <div class="is-ref-stage">
        <div class="is-single-ref-box">
          <strong>原始角色参考图</strong>
          ${ref ? `
            <img src="${ref.previewUrl}" alt="${B().escapeAttr(ref.name)}" />
            <div class="small muted">${B().escapeHtml(ref.name)}</div>
            <button id="is-clear-single-ref" class="secondary small-btn" type="button">移除参考图</button>
          ` : `
            <div class="muted small" style="padding:28px 8px;">请上传或从共享素材库选择 1 张人物图作为外貌锁定参考</div>
          `}
          <div class="row" style="margin-top:0;justify-content:center;">
            <label class="upload-trigger" for="is-char-upload">＋ 上传人物图</label>
            <input id="is-char-upload" type="file" accept="image/*" class="hidden" />
            <button id="is-char-pick-lib" class="upload-trigger" type="button">🗂️ 素材库选角</button>
          </div>
        </div>
        <div>
          ${sharedControlsHtml("character_ref")}
          <label class="field-label">快捷定妆模板（点击填入）</label>
          <div class="is-preset-pills">
            ${CHAR_PRESETS.map((txt, idx) => `<button type="button" class="choice-pill is-preset-btn" data-preset="${B().escapeAttr(txt)}">模板 ${idx + 1}</button>`).join("")}
          </div>
          ${promptEditorsHtml(
            "character_ref",
            "定妆 / 换装要求（描述保留哪些特征、服装与站姿）",
            "例如：保持图1人物五官发型一致，生成干净灰白棚拍背景的正面全身站姿定妆照...",
            "✨ AI 润色定妆提示词",
            "生成角色定妆照"
          )}
        </div>
      </div>
    `;
  }

  function renderFusionSubUI() {
    const st = modeStates.multi_fusion;
    return `
      <div class="is-backend-hint">多图融合合成：将多个角色、场景或道具图按 图1 / 图2 / 图3 / 图4 融进同一画面（仅 Qwen2.1）</div>
      <div class="row" style="margin-top:0;">
        <button id="is-fusion-pick-char" class="upload-trigger" type="button">＋ 选角色参考图</button>
        <button id="is-fusion-pick-scene" class="upload-trigger" type="button">＋ 选场景/道具图</button>
        <label class="upload-trigger" for="is-fusion-upload">＋ 上传本地参考图</label>
        <input id="is-fusion-upload" type="file" accept="image/*" multiple class="hidden" />
        <span class="small muted">已选 ${st.refs.length}/4 张（提示词里直接用“图1”“图2”指代对应图片）</span>
      </div>
      <div class="is-fusion-grid">
        ${[0, 1, 2, 3].map((slotIdx) => {
          const item = st.refs[slotIdx];
          return item ? `
            <div class="is-fusion-slot">
              <div class="panel-head" style="margin-bottom:0;">
                <strong>图${slotIdx + 1} · ${B().escapeHtml(item.roleLabel || "参考图")}</strong>
                <button type="button" class="ref-chip-remove is-rm-slot" data-slot="${slotIdx}">×</button>
              </div>
              <img src="${item.previewUrl}" alt="${B().escapeAttr(item.name)}" />
              <div class="small muted">${B().escapeHtml(item.name)}</div>
            </div>
          ` : `
            <div class="is-fusion-slot" style="justify-content:center;align-items:center;min-height:175px;border-style:dashed;">
              <span class="muted small">图${slotIdx + 1} 空位</span>
            </div>
          `;
        }).join("")}
      </div>
      ${sharedControlsHtml("multi_fusion")}
      <label class="field-label">快捷融合模板</label>
      <div class="is-preset-pills">
        ${FUSION_PRESETS.map((txt, idx) => `<button type="button" class="choice-pill is-preset-btn" data-preset="${B().escapeAttr(txt)}">融合模板 ${idx + 1}</button>`).join("")}
      </div>
      ${promptEditorsHtml(
        "multi_fusion",
        "融合构图描述（指明图1、图2 在画面中的位置、互动动作与光照统一）",
        "例如：将图1角色自然放在图2咖啡馆靠窗木桌旁坐下，她抬头微笑看镜头，保持图2右侧暖阳窗光与景深一致...",
        "✨ AI 润色多图融合提示词",
        "生成多图融合"
      )}
    `;
  }

  function renderEditSubUI() {
    const st = modeStates.edit;
    const srcRef = st.refs[0] || null;
    const extraRef = st.refs[1] || null;
    return `
      <div class="is-backend-hint">基于成图改图：以待修改原图（图1）为基础，按意见调整动作、景别、光影或细节（仅 Qwen2.1）</div>
      <div class="is-ref-stage">
        <div class="is-single-ref-box">
          <strong>待修改原图 (图1)</strong>
          ${srcRef ? `
            <img src="${srcRef.previewUrl}" alt="${B().escapeAttr(srcRef.name)}" />
            <div class="small muted">${B().escapeHtml(srcRef.name)}</div>
            <button id="is-clear-single-ref" class="secondary small-btn" type="button">清除原图</button>
          ` : `
            <div class="muted small" style="padding:24px 8px;">可点击下方历史画廊中任意成图的「基于此图修改」，或手动上传/从素材库选择原图</div>
          `}
          <div class="row" style="margin-top:0;justify-content:center;">
            <label class="upload-trigger" for="is-edit-upload">＋ 上传待改图</label>
            <input id="is-edit-upload" type="file" accept="image/*" class="hidden" />
            <button id="is-edit-pick-lib" class="upload-trigger" type="button">🗂️ 素材库选图</button>
          </div>
          ${extraRef ? `
            <div class="ref-chip" style="width:100%;justify-content:space-between;">
              <span>图2 · ${B().escapeHtml(extraRef.name)}</span>
              <button type="button" class="ref-chip-remove is-rm-slot" data-slot="1">×</button>
            </div>
          ` : `
            <button id="is-edit-add-extra" class="secondary small-btn" type="button">＋ 附加第2张风格/替换参考图</button>
          `}
        </div>
        <div>
          ${sharedControlsHtml("edit")}
          ${promptEditorsHtml(
            "edit",
            "",
            "",
            "✨ AI 按意见改写提示词",
            "按意见重新出图"
          )}
        </div>
      </div>
    `;
  }

  function fileToUploadRef(file, roleLabel = "参考图") {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve({
        kind: "upload",
        filename: file.name,
        name: file.name,
        data_url: reader.result,
        previewUrl: reader.result,
        roleLabel,
      });
      reader.readAsDataURL(file);
    });
  }

  async function renderImageStudioView() {
    const container = document.getElementById("view-image-studio");
    if (!container) return;
    await ensureCapabilitiesLoaded();

    let history = [];
    try {
      const res = await B().api("/api/image-studio/history");
      history = res.items || [];
    } catch (e) {
      B().showToast(e.message, "error");
    }

    const filteredHistory = historyFilter === "all"
      ? history
      : history.filter((it) => it.task_type === historyFilter);

    let subBodyHtml = "";
    if (activeMode === "t2i") subBodyHtml = renderT2ISubUI();
    else if (activeMode === "character_ref") subBodyHtml = renderCharRefSubUI();
    else if (activeMode === "multi_fusion") subBodyHtml = renderFusionSubUI();
    else subBodyHtml = renderEditSubUI();

    container.innerHTML = `
      <div class="panel">
        <div class="panel-head" style="margin-bottom:12px;">
          <div>
            <h2 style="margin-bottom:4px;">独立生图与融合工坊</h2>
            <div class="muted small">按任务能力隔离后端与交互界面，自由创作无需跑影片流水线</div>
          </div>
        </div>

        <div class="is-subtabs">
          ${MODES.map((m) => `
            <button type="button" class="is-subtab ${activeMode === m.key ? "active" : ""}" data-mode="${m.key}">
              <span>${m.label}</span>
              <small>${m.sub}</small>
            </button>
          `).join("")}
        </div>

        ${subBodyHtml}
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2>近期出图记录（${filteredHistory.length} 张）</h2>
          <div class="row" style="margin-top:0;">
            <div class="filter-pills">
              <button type="button" class="choice-pill is-hist-filter ${historyFilter === "all" ? "active" : ""}" data-filter="all">全部</button>
              ${MODES.map((m) => `<button type="button" class="choice-pill is-hist-filter ${historyFilter === m.key ? "active" : ""}" data-filter="${m.key}">${m.label}</button>`).join("")}
            </div>
            <button id="is-refresh-history" class="secondary small-btn" type="button">刷新</button>
          </div>
        </div>
        ${filteredHistory.length ? `
          <div class="gallery-grid">
            ${filteredHistory.map((it) => `
              <div class="card">
                <div class="panel-head" style="margin-bottom:4px;">
                  <strong>${B().escapeHtml((MODES.find((m) => m.key === it.task_type) || {}).label || it.task_type)}</strong>
                  <div class="row" style="margin-top:0;gap:5px;">
                    ${it.qa_score != null ? `<span class="pill ${it.qa_passed !== false && it.qa_score >= 7 ? "ok" : ""}">QA ${it.qa_score}分</span>` : ""}
                    <span class="pill">${it.width}×${it.height} · ${B().escapeHtml(it.backend)}</span>
                  </div>
                </div>
                <img src="/api/image-studio/files/${encodeURIComponent(it.filename)}?t=${encodeURIComponent(it.created_at || "")}" alt="${B().escapeAttr(it.item_id)}" />
                <div class="muted small">${B().escapeHtml(it.revision_note || it.user_idea || it.prompt).slice(0, 120)}</div>
                ${it.qa_notes ? `<div class="muted small" style="margin-top:2px;">${B().escapeHtml(it.qa_notes)}</div>` : ""}
                <div class="row" style="margin-top:4px;">
                  <button type="button" class="small-btn is-edit-item" data-id="${it.item_id}">基于此图修改</button>
                  <button type="button" class="secondary small-btn is-inspect-item" data-id="${it.item_id}">🔍 VLM 评分质检</button>
                  ${(it.qa_fix_prompt && (it.qa_passed === false || (it.qa_score != null && it.qa_score < 8))) ? `<button type="button" class="small-btn is-fix-item" data-id="${it.item_id}">✨ 按质检建议改图</button>` : ""}
                  <button type="button" class="secondary small-btn is-save-lib" data-id="${it.item_id}">存入素材库</button>
                  <button type="button" class="secondary small-btn is-to-h3" data-id="${it.item_id}">去拍 H3 视频</button>
                  <a href="/api/image-studio/files/${encodeURIComponent(it.filename)}" download="${B().escapeAttr(it.filename)}"><button type="button" class="secondary small-btn">下载</button></a>
                  <button type="button" class="secondary small-btn is-del-item" data-id="${it.item_id}">删除</button>
                </div>
              </div>
            `).join("")}
          </div>
        ` : `<div class="muted small">当前分类暂无出图记录。</div>`}
      </div>
    `;

    B().autoResizeAll(container);
    const byId = new Map(history.map((it) => [it.item_id, it]));
    const st = modeStates[activeMode];

    container.querySelectorAll(".is-subtab").forEach((btn) => {
      btn.onclick = () => {
        snapshotActiveInputs();
        activeMode = btn.dataset.mode || "t2i";
        renderImageStudioView();
      };
    });

    container.querySelectorAll(".is-hist-filter").forEach((btn) => {
      btn.onclick = () => {
        snapshotActiveInputs();
        historyFilter = btn.dataset.filter || "all";
        renderImageStudioView();
      };
    });

    container.querySelectorAll(".is-preset-btn").forEach((btn) => {
      btn.onclick = () => {
        const ideaEl = document.getElementById("is-user-idea");
        if (ideaEl) {
          ideaEl.value = btn.dataset.preset || "";
          st.user_idea = ideaEl.value;
          B().autoResizeAll(container);
        }
      };
    });

    container.querySelectorAll(".is-rm-slot").forEach((btn) => {
      btn.onclick = () => {
        snapshotActiveInputs();
        st.refs.splice(Number(btn.dataset.slot), 1);
        renderImageStudioView();
      };
    });

    const clearSingleBtn = document.getElementById("is-clear-single-ref");
    if (clearSingleBtn) {
      clearSingleBtn.onclick = () => {
        snapshotActiveInputs();
        st.refs = [];
        renderImageStudioView();
      };
    }

    const bindSingleUpload = (inputId, roleLabel) => {
      const el = document.getElementById(inputId);
      if (!el) return;
      el.onchange = async (e) => {
        snapshotActiveInputs();
        const file = Array.from(e.target.files || []).find((f) => f.type.startsWith("image/"));
        if (!file) return;
        const refObj = await fileToUploadRef(file, roleLabel);
        if (st.refs.length) st.refs[0] = refObj;
        else st.refs.push(refObj);
        renderImageStudioView();
      };
    };
    bindSingleUpload("is-char-upload", "角色图");
    bindSingleUpload("is-edit-upload", "待改原图");

    const charPickLib = document.getElementById("is-char-pick-lib");
    if (charPickLib) {
      charPickLib.onclick = () => {
        snapshotActiveInputs();
        window.openLibraryPicker((asset) => {
          st.refs = [{
            kind: "lib",
            asset_id: asset.asset_id,
            filename: asset.filename,
            name: asset.name,
            previewUrl: `/api/library/${asset.asset_id}/file`,
            roleLabel: "角色图",
          }];
          renderImageStudioView();
        });
      };
    }

    const editPickLib = document.getElementById("is-edit-pick-lib");
    if (editPickLib) {
      editPickLib.onclick = () => {
        snapshotActiveInputs();
        window.openLibraryPicker((asset) => {
          const item = {
            kind: "lib",
            asset_id: asset.asset_id,
            filename: asset.filename,
            name: asset.name,
            previewUrl: `/api/library/${asset.asset_id}/file`,
            roleLabel: "待改原图",
          };
          if (st.refs.length) st.refs[0] = item;
          else st.refs.push(item);
          renderImageStudioView();
        });
      };
    }

    const editAddExtra = document.getElementById("is-edit-add-extra");
    if (editAddExtra) {
      editAddExtra.onclick = () => {
        snapshotActiveInputs();
        window.openLibraryPicker((asset) => {
          const extra = {
            kind: "lib",
            asset_id: asset.asset_id,
            filename: asset.filename,
            name: asset.name,
            previewUrl: `/api/library/${asset.asset_id}/file`,
            roleLabel: "辅助参考",
          };
          if (st.refs.length >= 2) st.refs[1] = extra;
          else st.refs.push(extra);
          renderImageStudioView();
        });
      };
    }

    const pickFusionLib = (btnId, roleLabel) => {
      const btn = document.getElementById(btnId);
      if (!btn) return;
      btn.onclick = () => {
        snapshotActiveInputs();
        window.openLibraryPicker((asset) => {
          if (st.refs.length >= 4) return B().showToast("最多支持 4 张参考图", "error");
          st.refs.push({
            kind: "lib",
            asset_id: asset.asset_id,
            filename: asset.filename,
            name: asset.name,
            previewUrl: `/api/library/${asset.asset_id}/file`,
            roleLabel,
          });
          renderImageStudioView();
        });
      };
    };
    pickFusionLib("is-fusion-pick-char", "角色");
    pickFusionLib("is-fusion-pick-scene", "场景/道具");

    const fusionUpload = document.getElementById("is-fusion-upload");
    if (fusionUpload) {
      fusionUpload.onchange = async (e) => {
        snapshotActiveInputs();
        const files = Array.from(e.target.files || []).filter((f) => f.type.startsWith("image/"));
        const room = Math.max(0, 4 - st.refs.length);
        for (const f of files.slice(0, room)) {
          st.refs.push(await fileToUploadRef(f, "参考图"));
        }
        renderImageStudioView();
      };
    }

    function buildRefsPayload(mode) {
      const refs = mode === "t2i" ? [] : modeStates[mode].refs;
      let parentItemId = null;
      const libIds = [];
      const uploadRefs = [];
      refs.forEach((r) => {
        if (r.kind === "history" && r.item_id && !parentItemId) parentItemId = r.item_id;
        else if (r.kind === "lib" && r.asset_id) libIds.push(r.asset_id);
        else if (r.kind === "upload" && r.data_url) uploadRefs.push({ filename: r.filename, data_url: r.data_url });
      });
      return { parentItemId, libIds, uploadRefs, totalCount: refs.length };
    }

    const polishBtn = document.getElementById("is-polish-btn");
    if (polishBtn) {
      polishBtn.onclick = async () => {
        snapshotActiveInputs();
        const ideaVal = activeMode === "edit" ? (st.feedback || "") : st.user_idea;
        if (!ideaVal.trim() && !st.prompt.trim()) {
          return B().showToast("请先输入构想或修改意见", "error");
        }
        const origText = polishBtn.textContent;
        polishBtn.disabled = true;
        polishBtn.textContent = "润色中...";
        try {
          const { parentItemId, libIds, uploadRefs } = buildRefsPayload(activeMode);
          const res = await B().api("/api/image-studio/polish", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              user_idea: activeMode === "edit" ? (st.user_idea || st.feedback || "") : st.user_idea,
              task_type: activeMode,
              current_prompt: st.prompt,
              feedback: activeMode === "edit" ? (st.feedback || "") : "",
              parent_item_id: parentItemId,
              library_asset_ids: libIds,
              ref_images: uploadRefs,
            }),
          });
          st.prompt = res.prompt || st.prompt;
          st.negative_prompt = res.negative_prompt || st.negative_prompt;
          st.notes_zh = res.notes_zh || "";
          B().showToast("AI 已润色提示词", "ok");
          renderImageStudioView();
        } catch (e) {
          B().showToast(e.message, "error");
        } finally {
          polishBtn.disabled = false;
          polishBtn.textContent = origText;
        }
      };
    }

    const genBtn = document.getElementById("is-generate-btn");
    if (genBtn) {
      genBtn.onclick = async () => {
        snapshotActiveInputs();
        const { parentItemId, libIds, uploadRefs, totalCount } = buildRefsPayload(activeMode);
        if (activeMode !== "t2i" && totalCount === 0) {
          return B().showToast("当前模式需要先选择至少 1 张参考图或原图", "error");
        }
        const effectivePrompt = (st.prompt || (activeMode === "edit" ? st.feedback : st.user_idea) || "").trim();
        if (!effectivePrompt) return B().showToast("请先填写提示词", "error");
        const origText = genBtn.textContent;
        genBtn.disabled = true;
        genBtn.textContent = "出图中（ComfyUI）...";
        try {
          await B().api("/api/image-studio/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              prompt: effectivePrompt,
              negative_prompt: st.negative_prompt,
              aspect_ratio: st.aspect_ratio,
              backend: st.backend,
              task_type: activeMode,
              user_idea: activeMode === "edit" ? (st.user_idea || st.feedback || "") : st.user_idea,
              parent_item_id: parentItemId,
              revision_note: activeMode === "edit" ? (st.feedback || "") : "",
              library_asset_ids: libIds,
              ref_images: uploadRefs,
              seed: st.seed.trim() ? Number(st.seed.trim()) : null,
            }),
          });
          B().showToast("出图完成！已存入下方画廊", "ok");
          renderImageStudioView();
        } catch (e) {
          B().showToast(e.message, "error");
        } finally {
          genBtn.disabled = false;
          genBtn.textContent = origText;
        }
      };
    }

    const refreshHistBtn = document.getElementById("is-refresh-history");
    if (refreshHistBtn) refreshHistBtn.onclick = () => { snapshotActiveInputs(); renderImageStudioView(); };

    container.querySelectorAll(".is-edit-item").forEach((btn) => {
      btn.onclick = () => {
        const it = byId.get(btn.dataset.id);
        if (!it) return;
        activeMode = "edit";
        const editSt = modeStates.edit;
        editSt.refs = [{
          kind: "history",
          item_id: it.item_id,
          filename: it.filename,
          name: it.item_id,
          previewUrl: `/api/image-studio/files/${encodeURIComponent(it.filename)}`,
          roleLabel: "待改原图",
        }];
        editSt.prompt = it.prompt || "";
        editSt.negative_prompt = it.negative_prompt || DEFAULT_NEG;
        editSt.aspect_ratio = it.aspect_ratio || "3:4";
        editSt.user_idea = it.user_idea || "";
        editSt.feedback = "";
        B().showToast("已切换到「基于成图改图」工作区并载入原图", "ok");
        renderImageStudioView();
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
    });

    container.querySelectorAll(".is-inspect-item").forEach((btn) => {
      btn.onclick = async () => {
        const orig = btn.textContent;
        btn.disabled = true;
        btn.textContent = "评分中...";
        try {
          const updated = await B().api(`/api/image-studio/items/${btn.dataset.id}/inspect`, { method: "POST" });
          B().showToast(`VLM 评分：${updated.qa_score ?? "-"}分（${updated.qa_passed ? "通过" : "建议改图"}）`, updated.qa_passed ? "ok" : "error");
          renderImageStudioView();
        } catch (e) {
          B().showToast(e.message, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = orig;
        }
      };
    });

    container.querySelectorAll(".is-fix-item").forEach((btn) => {
      btn.onclick = () => {
        const it = byId.get(btn.dataset.id);
        if (!it) return;
        activeMode = "edit";
        const editSt = modeStates.edit;
        editSt.refs = [{
          kind: "history",
          item_id: it.item_id,
          filename: it.filename,
          name: it.item_id,
          previewUrl: `/api/image-studio/files/${encodeURIComponent(it.filename)}`,
          roleLabel: "待改原图",
        }];
        editSt.prompt = it.qa_fix_prompt || it.prompt || "";
        editSt.negative_prompt = it.negative_prompt || DEFAULT_NEG;
        editSt.aspect_ratio = it.aspect_ratio || "3:4";
        editSt.user_idea = it.user_idea || "";
        editSt.feedback = it.qa_notes || "";
        B().showToast("已按质检修正建议载入「基于成图改图」工作区", "ok");
        renderImageStudioView();
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
    });

    container.querySelectorAll(".is-save-lib").forEach((btn) => {
      btn.onclick = async () => {
        const it = byId.get(btn.dataset.id);
        if (!it) return;
        const name = window.prompt("为存入共享素材库的资产命名：", (it.user_idea || it.item_id).slice(0, 20));
        if (name === null) return;
        await window.saveToLibrary({
          source_kind: "image_studio",
          item_id: it.item_id,
          name: name.trim() || it.item_id,
          category: it.aspect_ratio === "16:9" ? "scene" : "character",
          description: it.user_idea,
          prompt: it.prompt,
        });
      };
    });

    container.querySelectorAll(".is-to-h3").forEach((btn) => {
      btn.onclick = async () => {
        const it = byId.get(btn.dataset.id);
        if (!it) return;
        const saved = await window.saveToLibrary({
          source_kind: "image_studio",
          item_id: it.item_id,
          name: (it.user_idea || it.item_id).slice(0, 20),
          category: it.aspect_ratio === "16:9" ? "scene" : "character",
          description: it.user_idea,
          prompt: it.prompt,
        });
        if (saved) B().sendLibraryAssetToFilm(saved, "h3_direct");
      };
    });

    container.querySelectorAll(".is-del-item").forEach((btn) => {
      btn.onclick = async () => {
        if (!confirm("确定删除该生图记录吗？")) return;
        try {
          await B().api(`/api/image-studio/items/${btn.dataset.id}`, { method: "DELETE" });
          B().showToast("已删除记录", "ok");
          renderImageStudioView();
        } catch (e) {
          B().showToast(e.message, "error");
        }
      };
    });
  }

  window.renderImageStudioView = renderImageStudioView;
  window.addStudioLibraryRef = function (asset) {
    const isScene = asset.category === "scene";
    const targetMode = isScene ? "multi_fusion" : "character_ref";
    activeMode = targetMode;
    const targetState = modeStates[targetMode];
    const refEntry = {
      kind: "lib",
      asset_id: asset.asset_id,
      filename: asset.filename,
      name: asset.name,
      previewUrl: `/api/library/${asset.asset_id}/file`,
      roleLabel: isScene ? "场景" : "角色",
    };
    if (targetMode === "character_ref") {
      targetState.refs = [refEntry];
    } else if (!targetState.refs.some((r) => r.asset_id === asset.asset_id) && targetState.refs.length < 4) {
      targetState.refs.push(refEntry);
    }
  };
})();
