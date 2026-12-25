/* Wan Studio Frontend Controller */
const state = {
  activeTab: "i2v",
  startImage: null, // { name, url }
  endImage: null,   // { name, url }
  t2iWidth: 896,
  t2iHeight: 1152,
  installedLoras: [],
  assetCategory: "outputs",
  assetFolder: "",
  selectedAsset: null,
  activeJobPoll: null,
};

function $(id) { return document.getElementById(id); }

function toast(msg, duration = 2800) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add("hidden"), duration);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok && !data.error) throw new Error(`HTTP ${res.status}`);
  return data;
}

/* ==================== Navigation ==================== */
function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach(p => {
    p.classList.toggle("active", p.id === `panel-${tab}`);
  });
  if (tab === "assets") loadAssets();
  if (tab === "models") loadModels();
  if (tab === "workflow") loadWorkflowTemplates();
}

document.querySelectorAll(".nav-tab").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

/* ==================== Status & Telemetry ==================== */
async function pollStatus() {
  try {
    const data = await api("/api/status");
    const online = data.comfy && data.comfy.online;
    $("engineDot").className = `dot ${online ? "online" : "offline"}`;
    if (online) {
      const q = (data.comfy.running || 0) + (data.comfy.pending || 0);
      $("engineText").textContent = q > 0 ? `ComfyUI 运行中 (${q})` : "ComfyUI 已连接";
    } else {
      $("engineText").textContent = "ComfyUI 离线 (预览模式)";
    }
    if (data.comfy_public_url) {
      $("openComfyBtn").href = data.comfy_public_url;
    }
  } catch (e) {
    $("engineDot").className = "dot offline";
    $("engineText").textContent = "服务未响应";
  }
}

async function pollTelemetry() {
  try {
    const t = await api("/api/telemetry");
    const cur = t.latest || { gpu: 0, cpu: 0, vram_used_mb: 0, vram_total_mb: 0 };
    $("pillGpu").textContent = `GPU ${Math.round(cur.gpu)}%`;
    $("pillCpu").textContent = `CPU ${Math.round(cur.cpu)}%`;
    $("tpGpuName").textContent = t.gpu_name || "GPU Monitor";
    $("tpGpuNow").textContent = `${cur.gpu.toFixed(0)}%`;
    $("tpCpuNow").textContent = `${cur.cpu.toFixed(0)}%`;
    $("tpGpuPeak").textContent = `${(t.gpu_peak || 0).toFixed(0)}%`;
    $("tpCpuPeak").textContent = `${(t.cpu_peak || 0).toFixed(0)}%`;
    const usedG = (cur.vram_used_mb / 1024).toFixed(1);
    const totG = (cur.vram_total_mb / 1024).toFixed(1);
    $("tpVram").textContent = cur.vram_total_mb > 0 ? `${usedG} / ${totG} GB` : "N/A";
    renderTelemetrySvg(t.history || []);
  } catch (_) {}
}

function renderTelemetrySvg(pts) {
  const svg = $("telemetrySvg");
  if (!pts.length) { svg.innerHTML = ""; return; }
  const w = 320, h = 100;
  const toPath = (key) => pts.map((p, i) => {
    const x = pts.length === 1 ? w : (i / (pts.length - 1)) * w;
    const y = h - (Math.max(0, Math.min(100, p[key] || 0)) / 100) * (h - 10) - 5;
    return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  svg.innerHTML = `
    <line x1="0" y1="25" x2="320" y2="25" stroke="#1e293b" stroke-dasharray="3,3" />
    <line x1="0" y1="50" x2="320" y2="50" stroke="#1e293b" stroke-dasharray="3,3" />
    <line x1="0" y1="75" x2="320" y2="75" stroke="#1e293b" stroke-dasharray="3,3" />
    <path d="${toPath("cpu")}" fill="none" stroke="#60a5fa" stroke-width="1.8" />
    <path d="${toPath("gpu")}" fill="none" stroke="#10b981" stroke-width="2" />
  `;
}

$("telemetryToggle").addEventListener("click", (e) => {
  e.stopPropagation();
  $("telemetryPopover").classList.toggle("hidden");
});
document.addEventListener("click", (e) => {
  if (!$("telemetryPopover").contains(e.target) && e.target !== $("telemetryToggle")) {
    $("telemetryPopover").classList.add("hidden");
  }
});

/* ==================== Image Upload Slots (I2V) ==================== */
function updateI2vModeChip() {
  const chip = $("i2vModeChip");
  if (state.endImage) {
    chip.textContent = "首尾帧 FLF2V";
    chip.classList.add("flf");
  } else {
    chip.textContent = "单图 I2V";
    chip.classList.remove("flf");
  }
}

function setSlotImage(which, info) {
  if (which === "start") {
    state.startImage = info;
    $("startPreview").src = info.url;
    $("startPreview").classList.remove("hidden");
    $("startPlaceholder").classList.add("hidden");
    $("clearStartBtn").classList.remove("hidden");
  } else {
    state.endImage = info;
    $("endPreview").src = info.url;
    $("endPreview").classList.remove("hidden");
    $("endPlaceholder").classList.add("hidden");
    $("clearEndBtn").classList.remove("hidden");
  }
  updateI2vModeChip();
}

function clearSlot(which) {
  if (which === "start") {
    state.startImage = null;
    $("startPreview").classList.add("hidden");
    $("startPlaceholder").classList.remove("hidden");
    $("clearStartBtn").classList.add("hidden");
    $("startFileInput").value = "";
  } else {
    state.endImage = null;
    $("endPreview").classList.add("hidden");
    $("endPlaceholder").classList.remove("hidden");
    $("clearEndBtn").classList.add("hidden");
    $("endFileInput").value = "";
  }
  updateI2vModeChip();
}

async function uploadFileToSlot(file, which) {
  if (!file) return;
  toast(`正在上传 ${file.name}...`);
  const res = await api("/api/upload", {
    method: "POST",
    headers: { "X-Filename": encodeURIComponent(file.name) },
    body: file,
  });
  if (res.ok) {
    setSlotImage(which, { name: res.name, url: res.url });
    toast(`已载入${which === "start" ? "首帧" : "尾帧"}: ${res.name}`);
  } else {
    toast(`上传失败: ${res.error || "未知错误"}`);
  }
}

function bindUploadSlot(slotId, inputId, clearBtnId, which) {
  const slot = $(slotId), input = $(inputId);
  slot.addEventListener("click", (e) => {
    if (e.target.id === clearBtnId) return;
    input.click();
  });
  input.addEventListener("change", () => {
    if (input.files && input.files[0]) uploadFileToSlot(input.files[0], which);
  });
  slot.addEventListener("dragover", (e) => { e.preventDefault(); slot.classList.add("dragover"); });
  slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
  slot.addEventListener("drop", (e) => {
    e.preventDefault();
    slot.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadFileToSlot(e.dataTransfer.files[0], which);
    }
  });
  $(clearBtnId).addEventListener("click", (e) => {
    e.stopPropagation();
    clearSlot(which);
  });
}

bindUploadSlot("startSlot", "startFileInput", "clearStartBtn", "start");
bindUploadSlot("endSlot", "endFileInput", "clearEndBtn", "end");

async function sendAssetToI2v(category, relPath, which) {
  try {
    const res = await api("/api/use-asset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category, rel_path: relPath }),
    });
    if (res.ok) {
      setSlotImage(which, { name: res.name, url: res.url });
      switchTab("i2v");
      toast(`已设为 Wan 2.2 ${which === "start" ? "首帧" : "尾帧"}`);
    }
  } catch (e) {
    toast(`设置失败: ${e.message}`);
  }
}

/* ==================== LoRA Stack Builder ==================== */
function addLoraRow(containerId, withTarget = true) {
  const list = $(containerId);
  const row = document.createElement("div");
  row.className = withTarget ? "lora-row" : "lora-row t2i-row";

  const options = state.installedLoras.length
    ? state.installedLoras.map(l => `<option value="${l.name}">${l.name}</option>`).join("")
    : `<option value="">(暂未检测到 LoRA，请先在模型中心下载)</option>`;

  row.innerHTML = `
    <select class="lora-name">${options}</select>
    ${withTarget ? `
      <select class="lora-target" title="作用阶段">
        <option value="both">Both</option>
        <option value="high">High</option>
        <option value="low">Low</option>
      </select>` : ""}
    <input type="number" class="lora-strength" value="0.8" step="0.05" min="-2" max="2" title="权重" />
    <button type="button" class="lora-del" title="移除">×</button>
  `;
  row.querySelector(".lora-del").addEventListener("click", () => row.remove());
  list.appendChild(row);
}

function collectLoras(containerId) {
  const rows = $(containerId).querySelectorAll(".lora-row");
  const out = [];
  rows.forEach(r => {
    const name = r.querySelector(".lora-name").value;
    const strength = parseFloat(r.querySelector(".lora-strength").value || "1");
    const targetEl = r.querySelector(".lora-target");
    if (name) {
      out.push({ name, strength, target: targetEl ? targetEl.value : "both" });
    }
  });
  return out;
}

$("addI2vLoraBtn").addEventListener("click", () => addLoraRow("i2vLoraList", true));
$("addT2iLoraBtn").addEventListener("click", () => addLoraRow("t2iLoraList", false));

/* ==================== T2I Resolution Presets ==================== */
document.querySelectorAll("#t2iResPills .pill").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#t2iResPills .pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.t2iWidth = parseInt(btn.dataset.w, 10);
    state.t2iHeight = parseInt(btn.dataset.h, 10);
  });
});

/* ==================== Job Execution & Polling ==================== */
function renderOutputs(viewerId, outputs) {
  const viewer = $(viewerId);
  if (!outputs || !outputs.length) return;
  const html = outputs.map(o => {
    const fname = o.filename || o.name || "output";
    const rel = (o.rel_path || "").replace(/\\/g, "\\\\").replace(/'/g, "\\'");
    const media = o.type === "video"
      ? `<video src="${o.url}" controls autoplay loop muted playsinline></video>`
      : `<img src="${o.url}" alt="${fname}" />`;
    const sendBtns = o.type === "image"
      ? `<button class="btn-xs" onclick="sendAssetToI2v('outputs','${rel}','start')">🎬 设为首帧</button>
         <button class="btn-xs" onclick="sendAssetToI2v('outputs','${rel}','end')">🎞️ 设为尾帧</button>`
      : "";
    return `
      <div class="result-card">
        ${media}
        <div class="result-actions">
          ${sendBtns}
          <a class="btn-xs" href="${o.url}" download="${fname}" style="text-decoration:none;">⬇️ 下载</a>
        </div>
      </div>`;
  }).join("");
  viewer.innerHTML = `<div class="result-gallery">${html}</div>`;
}

function startPollingJob(promptId, statusBoxId, statusTextId, viewerId, interruptBtnId) {
  clearInterval(state.activeJobPoll);
  $(statusBoxId).classList.remove("hidden");
  if (interruptBtnId) $(interruptBtnId).classList.remove("hidden");
  const t0 = Date.now();

  state.activeJobPoll = setInterval(async () => {
    try {
      const st = await api(`/api/job/${promptId}`);
      const sec = Math.floor((Date.now() - t0) / 1000);
      if (st.state === "queued") {
        $(statusTextId).textContent = `排队中 (位置 #${st.queue_position || 1}) · 已等待 ${sec}s`;
      } else if (st.state === "running") {
        $(statusTextId).textContent = `ComfyUI GPU 渲染中... 已耗时 ${sec}s (可在顶部查看 GPU 利用率)`;
      } else if (st.state === "completed") {
        clearInterval(state.activeJobPoll);
        $(statusBoxId).classList.add("hidden");
        if (interruptBtnId) $(interruptBtnId).classList.add("hidden");
        renderOutputs(viewerId, st.outputs);
        toast(`生成完成！耗时 ${sec}s`);
        loadRecentStrips();
      } else if (st.state === "error" || st.state === "offline") {
        clearInterval(state.activeJobPoll);
        $(statusBoxId).classList.add("hidden");
        if (interruptBtnId) $(interruptBtnId).classList.add("hidden");
        toast(`任务异常: ${st.error || "请在原生 ComfyUI 画布查看报错"}`, 5000);
      }
    } catch (_) {}
  }, 1800);
}

function getI2vPayload(dryRun = false) {
  const [w, h] = $("i2vRes").value.split("x").map(Number);
  return {
    start_image: state.startImage ? state.startImage.name : "demo_start.png",
    end_image: state.endImage ? state.endImage.name : "",
    prompt: $("i2vPrompt").value.trim(),
    negative_prompt: $("i2vNegPrompt").value.trim(),
    width: w,
    height: h,
    length: parseInt($("i2vLength").value, 10),
    fps: 16,
    use_lightning: $("i2vLightning").checked,
    steps: $("i2vSteps").value ? parseInt($("i2vSteps").value, 10) : null,
    cfg: $("i2vCfg").value ? parseFloat($("i2vCfg").value) : null,
    shift: parseFloat($("i2vShift").value || "5.0"),
    seed: parseInt($("i2vSeed").value || "-1", 10),
    loras: collectLoras("i2vLoraList"),
    dry_run: dryRun,
  };
}

function getT2iPayload(dryRun = false) {
  return {
    prompt: $("t2iPrompt").value.trim(),
    negative_prompt: $("t2iNegPrompt").value.trim(),
    width: state.t2iWidth,
    height: state.t2iHeight,
    use_lightning: $("t2iLightning").checked,
    batch_size: parseInt($("t2iBatch").value, 10),
    seed: parseInt($("t2iSeed").value || "-1", 10),
    loras: collectLoras("t2iLoraList"),
    dry_run: dryRun,
  };
}

$("runI2vBtn").addEventListener("click", async () => {
  if (!state.startImage) return toast("请先上传或从文生图送入首帧参考图");
  const payload = getI2vPayload(false);
  $("i2vStatusBox").classList.remove("hidden");
  $("i2vStatusText").textContent = "正在提交 Wan 2.2 工作流到 ComfyUI...";
  const res = await api("/api/generate/i2v", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok && res.prompt_id) {
    startPollingJob(res.prompt_id, "i2vStatusBox", "i2vStatusText", "i2vViewer", "interruptI2vBtn");
  } else {
    $("i2vStatusBox").classList.add("hidden");
    toast(res.error || "提交失败", 4500);
  }
});

$("interruptI2vBtn").addEventListener("click", async () => {
  await api("/api/interrupt", { method: "POST", body: "{}" });
  toast("已发送中断信号");
});

$("runT2iBtn").addEventListener("click", async () => {
  const payload = getT2iPayload(false);
  if (!payload.prompt) return toast("请输入画面描述提示词");
  $("t2iStatusBox").classList.remove("hidden");
  $("t2iStatusText").textContent = "正在提交 Qwen-Image 文生图任务...";
  const res = await api("/api/generate/t2i", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok && res.prompt_id) {
    startPollingJob(res.prompt_id, "t2iStatusBox", "t2iStatusText", "t2iViewer", null);
  } else {
    $("t2iStatusBox").classList.add("hidden");
    toast(res.error || "提交失败", 4500);
  }
});

$("i2vToJsonBtn").addEventListener("click", async () => {
  const res = await api("/api/generate/i2v", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(getI2vPayload(true)),
  });
  if (res.workflow) {
    $("wfJsonEditor").value = JSON.stringify(res.workflow, null, 2);
    switchTab("workflow");
    toast("已导出当前 Wan 2.2 参数到开放工作流编辑器");
  }
});

$("t2iToJsonBtn").addEventListener("click", async () => {
  const res = await api("/api/generate/t2i", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(getT2iPayload(true)),
  });
  if (res.workflow) {
    $("wfJsonEditor").value = JSON.stringify(res.workflow, null, 2);
    switchTab("workflow");
    toast("已导出当前 Qwen-Image 参数到开放工作流编辑器");
  }
});

/* ==================== Recent Strips & Assets ==================== */
async function loadRecentStrips() {
  try {
    const data = await api("/api/assets?category=outputs");
    const videos = (data.items || []).filter(i => i.type === "video").slice(0, 8);
    const images = (data.items || []).filter(i => i.type === "image").slice(0, 8);

    const i2vGrid = $("i2vRecentGrid");
    if (videos.length) {
      i2vGrid.innerHTML = videos.map((v, idx) => `
        <div class="strip-item" data-idx="${idx}">
          <video src="${v.url}" muted></video>
          <span>${v.name}</span>
        </div>`).join("");
      i2vGrid.querySelectorAll(".strip-item").forEach((el, idx) => {
        el.addEventListener("click", () => renderOutputs("i2vViewer", [videos[idx]]));
      });
    } else {
      i2vGrid.innerHTML = `<span class="muted">暂无历史视频</span>`;
    }

    const t2iGrid = $("t2iRecentGrid");
    if (images.length) {
      t2iGrid.innerHTML = images.map((img, idx) => `
        <div class="strip-item" data-idx="${idx}">
          <img src="${img.url}" alt="${img.name}" />
          <span>${img.name}</span>
        </div>`).join("");
      t2iGrid.querySelectorAll(".strip-item").forEach((el, idx) => {
        el.addEventListener("click", () => renderOutputs("t2iViewer", [images[idx]]));
      });
    } else {
      t2iGrid.innerHTML = `<span class="muted">暂无历史图片</span>`;
    }
  } catch (_) {}
}

async function loadAssets() {
  const data = await api(`/api/assets?category=${state.assetCategory}&folder=${encodeURIComponent(state.assetFolder)}`);
  const sel = $("assetFolderSelect");
  sel.innerHTML = (data.folders || [""]).map(f =>
    `<option value="${f}" ${f === data.folder ? "selected" : ""}>📁 ${f || "全部文件 (根目录)"}</option>`
  ).join("");

  const grid = $("assetsGrid");
  if (!data.items || !data.items.length) {
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;margin:auto;"><h3>当前目录暂无资产</h3><p>生成的图片/视频或上传的参考图会自动归档在这里。</p></div>`;
    return;
  }

  grid.innerHTML = data.items.map(item => `
    <div class="asset-card ${state.selectedAsset && state.selectedAsset.rel_path === item.rel_path ? "selected" : ""}" data-rel="${item.rel_path}">
      ${item.type === "video"
        ? `<video class="asset-thumb" src="${item.url}" muted></video>`
        : `<img class="asset-thumb" src="${item.url}" alt="${item.name}" />`}
      <div class="asset-meta">
        <div class="asset-name" title="${item.name}">${item.name}</div>
        <div class="asset-sub">${item.type.toUpperCase()} · ${(item.size_bytes / 1024 / 1024).toFixed(2)} MB</div>
      </div>
    </div>
  `).join("");

  grid.querySelectorAll(".asset-card").forEach((card, idx) => {
    card.addEventListener("click", () => selectAsset(data.items[idx], data.folders));
  });
}

function selectAsset(item, folders) {
  state.selectedAsset = item;
  const insp = $("assetInspector");
  const folderOpts = (folders || [""]).map(f => `<option value="${f}">${f || "(根目录)"}</option>`).join("");
  insp.innerHTML = `
    ${item.type === "video"
      ? `<video class="insp-media" src="${item.url}" controls autoplay loop muted></video>`
      : `<img class="insp-media" src="${item.url}" alt="${item.name}" />`}
    <div>
      <div style="font-weight:600;word-break:break-all;">${item.name}</div>
      <div class="muted" style="margin-top:4px;">路径: ${item.category}/${item.rel_path}</div>
    </div>
    ${item.type === "image" ? `
      <div class="action-bar">
        <button class="btn-primary" onclick="sendAssetToI2v('${item.category}','${item.rel_path}','start')">🎬 设为首帧</button>
        <button class="btn-ghost" onclick="sendAssetToI2v('${item.category}','${item.rel_path}','end')">🎞️ 设为尾帧</button>
      </div>` : ""}
    <div class="form-group">
      <label>移动到文件夹</label>
      <div class="inline-form">
        <select id="moveTargetSel" style="flex:1;">${folderOpts}</select>
        <button class="btn-ghost" id="doMoveBtn" type="button">移动</button>
      </div>
    </div>
    <div class="form-group">
      <label>重命名</label>
      <div class="inline-form">
        <input type="text" id="renameInput" value="${item.name}" style="flex:1;" />
        <button class="btn-ghost" id="doRenameBtn" type="button">保存</button>
      </div>
    </div>
    <div class="action-bar">
      <a class="btn-ghost" href="${item.url}" download="${item.name}" style="text-align:center;text-decoration:none;flex:1;">⬇️ 下载原文件</a>
      <button class="btn-danger" id="doDeleteBtn" type="button">删除</button>
    </div>
  `;

  $("doMoveBtn").onclick = async () => {
    await api("/api/assets/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: item.category, rel_path: item.rel_path, target_folder: $("moveTargetSel").value }),
    });
    toast("已移动");
    loadAssets();
  };
  $("doRenameBtn").onclick = async () => {
    await api("/api/assets/rename", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: item.category, rel_path: item.rel_path, new_name: $("renameInput").value }),
    });
    toast("已重命名");
    loadAssets();
  };
  $("doDeleteBtn").onclick = async () => {
    if (!confirm(`确定删除 ${item.name} 吗？`)) return;
    await api("/api/assets/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: item.category, rel_path: item.rel_path }),
    });
    state.selectedAsset = null;
    insp.innerHTML = `<div class="empty-state small"><p>已删除</p></div>`;
    toast("已删除");
    loadAssets();
    loadRecentStrips();
  };
}

document.querySelectorAll(".seg").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.assetCategory = btn.dataset.cat;
    state.assetFolder = "";
    loadAssets();
  });
});
$("assetFolderSelect").addEventListener("change", (e) => {
  state.assetFolder = e.target.value;
  loadAssets();
});
$("createFolderBtn").addEventListener("click", async () => {
  const name = $("newFolderInput").value.trim();
  if (!name) return;
  await api("/api/assets/folder", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ category: state.assetCategory, name }),
  });
  $("newFolderInput").value = "";
  toast(`已创建文件夹 ${name}`);
  loadAssets();
});
$("refreshAssetsBtn").addEventListener("click", loadAssets);

/* ==================== Models & LoRA Hub ==================== */
async function loadModels() {
  try {
    const data = await api("/api/models");
    state.installedLoras = (data.installed && data.installed.loras) || [];

    // Packs
    const packsHtml = Object.entries(data.packs || {}).map(([pid, p]) => {
      const done = p.installed_count === p.total_count;
      return `
        <div class="card">
          <div class="section-head">
            <h3>${p.name}</h3>
            <span class="mode-chip ${done ? "" : "flf"}">${p.installed_count}/${p.total_count} · ${p.total_gb} GB</span>
          </div>
          <p class="muted">${p.desc}</p>
          <div class="pack-files">
            ${p.files.map(f => `
              <div class="pack-file">
                <span>${f.subdir}/${f.filename} (${f.size_gb}G)</span>
                <span class="${f.installed ? "ok" : "miss"}">${f.installed ? "✓ 已就绪" : "○ 未下载"}</span>
              </div>`).join("")}
          </div>
          <button class="btn-primary" onclick="downloadPack('${pid}')" ${done ? "disabled" : ""}>
            ${done ? "✓ 套件已完整安装" : "⬇️ 一键拉取缺失文件 (HF 免登录)"}
          </button>
        </div>`;
    }).join("");
    $("packsGrid").innerHTML = packsHtml;

    // Downloads
    const dls = data.downloads || [];
    $("dlTasksList").innerHTML = dls.length
      ? dls.map(d => `
          <div class="dl-item">
            <div class="section-head">
              <strong>${d.subdir}/${d.filename}</strong>
              <span class="muted">${d.status} · ${d.progress}% ${d.speed_mbps ? `(${d.speed_mbps} MB/s)` : ""}</span>
            </div>
            ${d.error ? `<div style="color:#fca5a5;font-size:11px;margin-top:4px;">${d.error}</div>` : ""}
            <div class="dl-bar-bg"><div class="dl-bar-fill" style="width:${d.progress}%"></div></div>
          </div>`).join("")
      : `<div class="muted">当前无后台下载任务</div>`;

    // Installed
    const cats = [
      ["loras", "LoRA (loras/)"],
      ["diffusion_models", "底模 (diffusion_models/)"],
      ["text_encoders", "文本编码器 (text_encoders/)"],
      ["vae", "VAE (vae/)"],
    ];
    $("installedModelsGrid").innerHTML = cats.map(([k, title]) => {
      const items = (data.installed && data.installed[k]) || [];
      return `
        <div class="inst-col">
          <h4>${title} (${items.length})</h4>
          ${items.length
            ? items.map(i => `<div class="inst-item"><span title="${i.name}">${i.name}</span><span class="muted">${i.size_mb}M</span></div>`).join("")
            : `<div class="muted">空</div>`}
        </div>`;
    }).join("");
  } catch (_) {}
}

window.downloadPack = async (packId) => {
  const res = await api("/api/models/download-pack", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pack_id: packId }),
  });
  toast(res.ok ? `已启动 ${(res.tasks || []).length} 个后台下载任务` : (res.error || "失败"));
  loadModels();
};

$("startDlBtn").addEventListener("click", async () => {
  const url = $("dlUrl").value.trim();
  if (!url) return toast("请输入模型或 LoRA 下载链接");
  const res = await api("/api/models/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url,
      subdir: $("dlSubdir").value,
      filename: $("dlFilename").value.trim(),
      civitai_token: $("dlToken").value.trim(),
    }),
  });
  if (res.ok) {
    $("dlUrl").value = "";
    $("dlFilename").value = "";
    toast(`已加入后台下载: ${res.task.filename}`);
    loadModels();
  } else {
    toast(res.error || "下载启动失败");
  }
});
$("refreshModelsBtn").addEventListener("click", loadModels);

/* ==================== Open Workflow Runner ==================== */
async function loadWorkflowTemplates() {
  const data = await api("/api/workflow-templates");
  const list = $("wfTemplateList");
  list.innerHTML = (data.templates || []).map((t, i) => `
    <button type="button" class="wf-item" data-idx="${i}">
      <strong>${t.name}</strong>
      <div class="muted" style="margin-top:3px;">${Object.keys(t.content).length} 个原生 ComfyUI 节点</div>
    </button>
  `).join("");
  list.querySelectorAll(".wf-item").forEach(btn => {
    btn.addEventListener("click", () => {
      const t = data.templates[parseInt(btn.dataset.idx, 10)];
      $("wfJsonEditor").value = JSON.stringify(t.content, null, 2);
      toast(`已载入模板 ${t.name}`);
    });
  });
  if (!$("wfJsonEditor").value && data.templates && data.templates[0]) {
    $("wfJsonEditor").value = JSON.stringify(data.templates[0].content, null, 2);
  }
}

$("wfFileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("wfJsonEditor").value = await file.text();
  toast(`已导入 ${file.name}`);
});

$("downloadWfBtn").addEventListener("click", () => {
  const txt = $("wfJsonEditor").value;
  if (!txt) return;
  const blob = new Blob([txt], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "wan_studio_workflow_api.json";
  a.click();
});

$("runCustomWfBtn").addEventListener("click", async () => {
  let wf;
  try { wf = JSON.parse($("wfJsonEditor").value); }
  catch (e) { return toast(`JSON 语法错误: ${e.message}`); }
  const res = await api("/api/generate/custom", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workflow: wf }),
  });
  const box = $("wfResultBox");
  box.classList.remove("hidden");
  box.innerHTML = `<pre style="white-space:pre-wrap;">${JSON.stringify(res, null, 2)}</pre>`;
  toast(res.ok ? `已提交到 ComfyUI (ID: ${res.prompt_id})` : (res.error || "提交失败"));
});

/* ==================== Init ==================== */
pollStatus();
pollTelemetry();
loadModels();
loadRecentStrips();
setInterval(pollStatus, 5000);
setInterval(pollTelemetry, 3000);
setInterval(() => { if (state.activeTab === "models") loadModels(); }, 3000);
