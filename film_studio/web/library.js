/* Shared Asset Library module for Film Studio */
(function () {
  const CATEGORIES = [
    { key: "all", label: "全部" },
    { key: "character", label: "角色" },
    { key: "scene", label: "场景" },
    { key: "style", label: "画风" },
    { key: "prop", label: "道具" },
    { key: "other", label: "其他" },
  ];

  let activeCategory = "all";
  let activeQuery = "";
  let pickerCategory = "all";
  let pickerCallback = null;

  function B() {
    return window.StudioBridge;
  }

  function catLabel(cat) {
    return (CATEGORIES.find((c) => c.key === cat) || {}).label || cat;
  }

  async function fetchLibrary(category = "all", query = "") {
    const params = new URLSearchParams();
    if (category && category !== "all") params.set("category", category);
    if (query && query.trim()) params.set("q", query.trim());
    const qs = params.toString();
    const res = await B().api(`/api/library${qs ? "?" + qs : ""}`);
    return res.assets || [];
  }

  async function renderLibraryView() {
    const container = document.getElementById("view-library");
    if (!container) return;

    let assets = [];
    try {
      assets = await fetchLibrary(activeCategory, activeQuery);
    } catch (e) {
      B().showToast(e.message, "error");
    }

    container.innerHTML = `
      <div class="panel">
        <div class="panel-head">
          <div>
            <h2 style="margin-bottom:4px;">共享素材库 (Shared Asset Library)</h2>
            <div class="muted small">沉淀常用角色、空境场景、画风与道具图；自由生图与影片/H3 工坊可直接一键引用</div>
          </div>
          <label class="upload-trigger" for="lib-upload-input">＋ 上传本地图片入库</label>
          <input id="lib-upload-input" type="file" accept="image/*" multiple class="hidden" />
        </div>

        <div class="row" style="justify-content:space-between;">
          <div class="filter-pills">
            ${CATEGORIES.map((c) => `<button type="button" class="choice-pill lib-cat-pill ${activeCategory === c.key ? "active" : ""}" data-cat="${c.key}">${c.label}</button>`).join("")}
          </div>
          <div class="row" style="margin-top:0;flex:1;max-width:340px;">
            <input id="lib-search-input" type="text" value="${B().escapeAttr(activeQuery)}" placeholder="搜索名称、标签或提示词..." />
            <button id="lib-search-btn" class="secondary small-btn" type="button">搜索</button>
          </div>
        </div>
      </div>

      ${assets.length ? `
        <div class="gallery-grid">
          ${assets.map((a) => `
            <div class="card">
              <div class="panel-head" style="margin-bottom:4px;">
                <strong>${B().escapeHtml(a.name)}</strong>
                <span class="pill">${B().escapeHtml(catLabel(a.category))}</span>
              </div>
              <img src="/api/library/${a.asset_id}/file?t=${encodeURIComponent(a.created_at || "")}" alt="${B().escapeAttr(a.name)}" />
              <div class="muted small">${B().escapeHtml(a.description || a.prompt || "暂无描述").slice(0, 120)}</div>
              <div class="row" style="margin-top:4px;">
                <button type="button" class="small-btn lib-to-image" data-id="${a.asset_id}">送去自由生图</button>
                <button type="button" class="secondary small-btn lib-to-film" data-id="${a.asset_id}">送去拍影片/H3</button>
                <button type="button" class="secondary small-btn lib-del-btn" data-id="${a.asset_id}">删除</button>
              </div>
            </div>
          `).join("")}
        </div>
      ` : `<div class="panel muted">素材库暂无匹配图片。你可以点右上角上传，或在「自由生图」「定妆/分镜」里一键存入素材库。</div>`}
    `;

    const byId = new Map(assets.map((a) => [a.asset_id, a]));

    container.querySelectorAll(".lib-cat-pill").forEach((btn) => {
      btn.onclick = () => {
        activeCategory = btn.dataset.cat || "all";
        renderLibraryView();
      };
    });

    const doSearch = () => {
      activeQuery = (document.getElementById("lib-search-input")?.value || "").trim();
      renderLibraryView();
    };
    const searchBtn = document.getElementById("lib-search-btn");
    if (searchBtn) searchBtn.onclick = doSearch;
    const searchInput = document.getElementById("lib-search-input");
    if (searchInput) searchInput.onkeydown = (e) => { if (e.key === "Enter") doSearch(); };

    const upInput = document.getElementById("lib-upload-input");
    if (upInput) {
      upInput.onchange = async (e) => {
        const files = Array.from(e.target.files || []).filter((f) => f.type.startsWith("image/"));
        for (const f of files) {
          const dataUrl = await new Promise((resolve) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.readAsDataURL(f);
          });
          const catGuess = activeCategory !== "all" ? activeCategory : "character";
          await B().api("/api/library/upload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: f.name.replace(/\.[^.]+$/, ""),
              filename: f.name,
              data_url: dataUrl,
              category: catGuess,
            }),
          });
        }
        if (files.length) {
          B().showToast(`已上传 ${files.length} 个素材入库`, "ok");
          renderLibraryView();
        }
      };
    }

    container.querySelectorAll(".lib-to-image").forEach((btn) => {
      btn.onclick = () => {
        const asset = byId.get(btn.dataset.id);
        if (asset) B().sendLibraryAssetToImageStudio(asset);
      };
    });

    container.querySelectorAll(".lib-to-film").forEach((btn) => {
      btn.onclick = () => {
        const asset = byId.get(btn.dataset.id);
        if (asset) B().sendLibraryAssetToFilm(asset, "h3_direct");
      };
    });

    container.querySelectorAll(".lib-del-btn").forEach((btn) => {
      btn.onclick = async () => {
        const id = btn.dataset.id;
        if (!confirm("确定从共享素材库删除该素材吗？")) return;
        try {
          await B().api(`/api/library/${id}`, { method: "DELETE" });
          B().showToast("已删除素材", "ok");
          renderLibraryView();
        } catch (err) {
          B().showToast(err.message, "error");
        }
      };
    });
  }

  async function renderPickerGrid() {
    const filtersEl = document.getElementById("lib-picker-filters");
    const gridEl = document.getElementById("lib-picker-grid");
    if (!filtersEl || !gridEl) return;

    filtersEl.innerHTML = CATEGORIES.map((c) => `
      <button type="button" class="choice-pill picker-cat-btn ${pickerCategory === c.key ? "active" : ""}" data-cat="${c.key}">${c.label}</button>
    `).join("");
    filtersEl.querySelectorAll(".picker-cat-btn").forEach((btn) => {
      btn.onclick = () => {
        pickerCategory = btn.dataset.cat || "all";
        renderPickerGrid();
      };
    });

    const assets = await fetchLibrary(pickerCategory, "");
    if (!assets.length) {
      gridEl.innerHTML = `<div class="muted small">该分类下暂无素材，可先前往「共享素材库」上传或从生成结果存入。</div>`;
      return;
    }
    const byId = new Map(assets.map((a) => [a.asset_id, a]));
    gridEl.innerHTML = assets.map((a) => `
      <div class="picker-card" data-id="${a.asset_id}">
        <img src="/api/library/${a.asset_id}/file" alt="${B().escapeAttr(a.name)}" />
        <div class="small"><strong>${B().escapeHtml(a.name)}</strong></div>
        <div class="muted small">${B().escapeHtml(catLabel(a.category))}</div>
      </div>
    `).join("");
    gridEl.querySelectorAll(".picker-card").forEach((card) => {
      card.onclick = () => {
        const asset = byId.get(card.dataset.id);
        document.getElementById("library-picker-modal")?.classList.add("hidden");
        if (asset && typeof pickerCallback === "function") pickerCallback(asset);
      };
    });
  }

  window.openLibraryPicker = async function (onSelect) {
    pickerCallback = onSelect;
    document.getElementById("library-picker-modal")?.classList.remove("hidden");
    try {
      await renderPickerGrid();
    } catch (e) {
      B().showToast(e.message, "error");
    }
  };

  window.saveToLibrary = async function (payload) {
    try {
      const created = await B().api("/api/library/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      B().showToast(`已存入共享素材库：${created.name}`, "ok");
      return created;
    } catch (e) {
      B().showToast(e.message, "error");
      return null;
    }
  };

  window.renderLibraryView = renderLibraryView;

  const closePickerBtn = document.getElementById("btn-close-lib-picker");
  if (closePickerBtn) {
    closePickerBtn.onclick = () => document.getElementById("library-picker-modal")?.classList.add("hidden");
  }
  const pickerBackdrop = document.getElementById("library-picker-modal");
  if (pickerBackdrop) {
    pickerBackdrop.onclick = (e) => {
      if (e.target === pickerBackdrop) pickerBackdrop.classList.add("hidden");
    };
  }
})();
