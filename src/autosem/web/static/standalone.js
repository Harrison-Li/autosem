/* Local HTML companion: offline review and an optional authenticated local API. */
"use strict";

const standaloneConfig = window.SEM_STANDALONE;
const localSession = [...crypto.getRandomValues(new Uint8Array(32))].map(value => value.toString(16).padStart(2, "0")).join("");
const localState = {connected: false, connecting: false, base: "", file: null, imageData: null, resultLocal: true, source: "", previewUrl: null};
const coreUpdateControls = updateControls, coreReceiveResult = receiveResult;
const coreCalibrate = calibrate, coreToggleInstance = toggleInstance, coreDetectScalebar = detectScalebar;
const coreSelectComparison = selectComparison;

function localBase() {
  let url;
  try { url = new URL($("backend-url").value.trim()); }
  catch { throw new Error("请输入本地服务地址，例如 http://127.0.0.1:8787。"); }
  if (!["http:", "https:"].includes(url.protocol) || !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname) || url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
    throw new Error("仅支持本机或 SSH 转发的 http(s)://localhost:端口、127.0.0.1 或 [::1] 地址。");
  }
  return url.origin;
}

function offlineStatus(message = "离线可用 · 可导入图像、手动校准和查看已保存结果。新图分割与自动标尺需连接本地服务。") {
  localState.connected = false;
  state.status = null;
  $("model-status").textContent = "离线可用 · 未连接模型";
  $("refresh-status").classList.remove("ready");
  $("refresh-status").classList.add("unavailable");
  $("refresh-status").title = "点击连接本地模型服务；离线功能无需连接";
  $("connection-note").textContent = message;
  $("connection-panel").classList.remove("connected");
  updateControls();
}

async function localFetch(path, options = {}) {
  if (!localState.base) throw new Error("请先点击连接本地模型服务。");
  const url = new URL(path, `${localState.base}/`);
  if (url.origin !== localState.base || !url.pathname.startsWith("/api/")) throw new Error("拒绝向本地 API 以外的地址发送凭据。");
  const abort = new AbortController(), timeout = setTimeout(() => abort.abort(), 8000);
  try {
    const response = await fetch(url.href, {...options, credentials: "omit", cache: "no-store", signal: abort.signal,
      headers: {...options.headers, Authorization: `Bearer ${standaloneConfig.token}`, "X-SEM-Session": localSession}});
    const body = await response.blob();
    return new Response(body, {status: response.status, statusText: response.statusText, headers: response.headers});
  } catch (failure) {
    const message = failure.name === "AbortError" ? "连接超时（8 秒）。离线功能仍可使用。" : "未连接到本地模型服务。请确认服务已运行，且浏览器允许访问本地网络；离线功能仍可使用。";
    offlineStatus(message);
    throw new Error(message);
  } finally { clearTimeout(timeout); }
}

api = async function(path, body, method = body === undefined ? "GET" : "POST") {
  const options = {method};
  if (body !== undefined) {
    options.body = body instanceof FormData ? body : JSON.stringify(body);
    if (!(body instanceof FormData)) options.headers = {"Content-Type": "application/json"};
  }
  const response = await localFetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail || data?.error;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map(item => item.msg).join("；") : `本地服务返回 ${response.status}。`);
  }
  if (!data) throw new Error("本地服务未返回有效的 JSON 数据。");
  return data;
};

refreshStatus = async function() {
  if (localState.connecting || state.busy) return;
  localState.connecting = true;
  $("connect-backend").disabled = true;
  $("model-status").textContent = "正在连接 · 最多 8 秒";
  $("connection-note").textContent = "正在检查本地模型服务…";
  clearError();
  try {
    const base = localBase();
    if (base !== localState.base && state.image) state.image.local = true;
    localState.base = base;
    state.status = await api("/api/status");
    localState.connected = true;
    renderModelStatus();
    $("connection-panel").classList.add("connected");
    $("connection-note").textContent = `已连接 ${base}。当前使用 SEM 微调 cyto3 v2。上传内容仅在运行分割或自动标尺时发送到此服务。`;
  } catch (failure) { offlineStatus(failure.message); }
  finally { localState.connecting = false; $("connect-backend").disabled = false; updateControls(); }
};

updateControls = function() {
  coreUpdateControls();
  const enabled = Boolean(state.image) && !state.busy;
  $("btn-scalebar-detect").disabled = !enabled || !localState.connected || state.status?.ocr_available === false;
  $("btn-scalebar-detect").title = localState.connected ? "识别文字与标尺线，核对后应用" : "连接本地服务后可使用 RapidOCR；手动校准始终可用";
  $("btn-run").disabled = !enabled || !localState.connected || !modelStatus()?.checkpoint_available;
  $("btn-run").title = localState.connected ? "使用当前连接的真实模型生成实例 mask" : "新图分割需要连接本地模型服务";
  $("load-example").disabled = state.busy;
  $("connect-backend").disabled = localState.connecting || state.busy;
  $("backend-url").disabled = state.busy || localState.connecting;
  if ($("local-json-file")) $("local-json-file").disabled = state.busy;
  for (const id of ["dl-tiff", "dl-npy", "dl-bundle"]) {
    const available = Boolean(state.result) && !state.busy && localState.connected && !localState.resultLocal;
    $(id).setAttribute("aria-disabled", !available);
    $(id).tabIndex = available ? 0 : -1;
    $(id).title = available ? "下载真实模型生成的实例 mask" : "离线记录不包含逐像素 mask；连接服务并重新分割后可下载";
    if (!available) $(id).removeAttribute("href");
  }
  for (const id of ["dl-csv", "dl-json", "dl-overlay"]) {
    if (state.result && !state.busy) $(id).href = "#";
  }
  $("export-note").textContent = state.result ? (localState.resultLocal ? "离线导出 CSV、带原图的 JSON 和轮廓 PNG；mask 需在线重新推理" : "CSV / JSON / PNG 可离线导出；mask 从当前服务下载") : "加载已保存结果或完成分割后可导出";
};

async function loadLocalImage(source) {
  const image = new Image();
  await new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error("浏览器无法读取这张图像。离线导入请使用 PNG 或 JPG；TIFF 请先转换格式。"));
    image.src = source;
  });
  if (image.naturalWidth < 16 || image.naturalHeight < 16 || image.naturalWidth > 4096 || image.naturalHeight > 4096) throw new Error("图像宽高须在 16–4096 px 之间。");
  return image;
}

function showLocalImage(image, filename) {
  if (localState.previewUrl) URL.revokeObjectURL(localState.previewUrl);
  localState.previewUrl = image.src.startsWith("blob:") ? image.src : null;
  state.image = {image_id: `local-${Date.now()}`, width: image.naturalWidth, height: image.naturalHeight, filename, calibration: null, local: true};
  state.base = image;
  state.line = []; state.manual = false; state.pendingPoint = null;
  localState.resultLocal = true; localState.source = ""; localState.imageData = null;
  for (const id of ["calib-bar-px", "calib-value", "pixel-size"]) $(id).value = "";
  $("calib-unit").value = "nm";
  $("scalebar-result").hidden = true;
  $("image-meta").textContent = `${filename} · ${state.image.width} × ${state.image.height} px · 本地导入`;
  $("image-dimensions").textContent = `${state.image.width} × ${state.image.height} px`;
  $("content-height").value = state.image.height;
  $("content-height").max = state.image.height;
  $("stage-subtitle").textContent = filename;
  $("empty").hidden = true;
  clearResult("图像已在本地打开。可手动校准；连接本地模型服务后运行分割与计数。");
  renderCalibration(); fit();
}

upload = async function(file) {
  if (!file || state.busy) return;
  await withBusy("正在本地打开图像…", async () => {
    if (file.size > 25 * 1024 * 1024) throw new Error("图像文件不能超过 25 MB。");
    const source = URL.createObjectURL(file);
    try { const image = await loadLocalImage(source); showLocalImage(image, file.name); localState.file = file; }
    catch (failure) { URL.revokeObjectURL(source); throw failure; }
  });
  $("file").value = "";
};

async function ensureRemoteImage() {
  if (!localState.connected) throw new Error("请先连接本地模型服务。");
  if (!state.image?.local) return;
  if (!localState.file) throw new Error("请重新导入图像后运行模型。");
  const calibration = state.image.calibration;
  const form = new FormData(); form.append("file", localState.file, state.image.filename);
  const info = await api("/api/images", form);
  if (info.width !== state.image.width || info.height !== state.image.height) throw new Error("服务解码的图像尺寸发生变化，已停止分析以避免错位。");
  const digest = await crypto.subtle.digest("SHA-256", await localState.file.arrayBuffer());
  const sha = [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, "0")).join("");
  if (info.source?.upload_sha256 !== sha) throw new Error("服务收到的图像与本地原图 SHA256 不一致，已停止分析。");
  if (calibration) await api(`/api/images/${info.image_id}/calibration`, {pixel_size_nm: calibration.pixel_size_nm});
  state.image = {...info, local: false, calibration};
  if (state.comparison?.saved) {
    for (const collection of [state.comparison.runs, state.comparison.reviews]) {
      for (const run of Object.values(collection)) run.image_id = info.image_id;
    }
    localState.resultLocal = true;
  } else if (!localState.resultLocal || state.comparison) {
    clearResult("图像已发送到当前服务；请重新运行模型以生成此连接的结果。");
    localState.resultLocal = true;
  }
}

function summarizeLocal() {
  const result = state.result, scale = state.image.calibration?.pixel_size_nm;
  result.calibration = state.image.calibration;
  result.unit = scale ? "nm" : "px";
  for (const item of result.instances) {
    delete item.area_nm2; delete item.equivalent_diameter_nm;
    if (scale) { item.area_nm2 = item.area_px2 * scale ** 2; item.equivalent_diameter_nm = item.equivalent_diameter_px * scale; }
  }
  const kept = result.instances.filter(item => !item.excluded), values = kept.map(item => scale ? item.equivalent_diameter_nm : item.equivalent_diameter_px).sort((a, b) => a - b);
  result.raw_count = result.instances.length; result.count = kept.length; result.excluded_count = result.raw_count - result.count;
  result.border_count = kept.filter(item => item.touches_border).length;
  const mid = Math.floor(values.length / 2);
  result.median_diameter = values.length ? (values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2) : null;
  result.coverage = kept.reduce((sum, item) => sum + item.area_px2, 0) / (result.width * result.content_height);
  const bins = Math.min(20, Math.max(1, Math.ceil(Math.sqrt(values.length))));
  let minimum = values[0], maximum = values.at(-1);
  if (minimum === maximum) { minimum -= .5; maximum += .5; }
  const edges = values.length ? Array.from({length: bins + 1}, (_, index) => minimum + (maximum - minimum) * index / bins) : [];
  const counts = values.length ? Array(bins).fill(0) : [];
  for (const value of values) counts[Math.min(bins - 1, Math.floor((value - minimum) / (maximum - minimum) * bins))]++;
  result.histogram = {edges, counts};
  localState.resultLocal = true;
  receiveResult({image_id: state.image.image_id, run_id: state.runId, result});
}

calibrate = async function(mode) {
  if (!state.image) return;
  if (!state.image.local && !localState.resultLocal && localState.connected) return coreCalibrate(mode);
  await withBusy("正在本地更新尺寸测量…", async () => {
    let calibration = null;
    if (mode !== "clear") {
      const units = {nm: 1, "µm": 1000, mm: 1000000, "Å": .1, pm: .001};
      const scale = mode === "pixel" ? positive("pixel-size", "像素尺寸") : positive("calib-value", "标尺标注长度") * units[$("calib-unit").value] / positive("calib-bar-px", "标尺像素长度");
      if (!Number.isFinite(scale) || scale <= 0) throw new Error("像素尺寸须为有限正数。");
      calibration = {pixel_size_nm: scale, method: "manual", source: "standalone_html"};
    }
    if (!state.image.local && localState.connected) await api(`/api/images/${state.image.image_id}/calibration`, calibration ? {pixel_size_nm: calibration.pixel_size_nm} : {clear: true});
    clearComparison();
    state.image.calibration = calibration;
    renderCalibration();
    if (mode === "clear") { $("pixel-size").value = ""; $("scalebar-result").hidden = true; }
    else if (!$("scalebar-result").hidden) $("scalebar-result").textContent = "手动校准已应用。";
    if (state.result) summarizeLocal();
    draw();
  });
};

toggleInstance = async function(instanceId) {
  if (!state.result || state.busy) return;
  if (!localState.resultLocal && localState.connected) return coreToggleInstance(instanceId);
  const instance = state.result.instances.find(item => item.instance_id === instanceId);
  if (instance) { instance.excluded = !instance.excluded; summarizeLocal(); }
};

detectScalebar = async function() {
  if (state.busy) return;
  if (!localState.connected) return error("自动识别标尺需要连接本地 RapidOCR 服务；也可直接手动标两端。");
  let ready = false;
  await withBusy("正在将图像发送到本地服务…", async () => { await ensureRemoteImage(); ready = true; });
  if (ready) await coreDetectScalebar();
};

receiveResult = function(run) {
  coreReceiveResult(run);
  const prefix = localState.resultLocal ? (localState.source || "已保存的真实推理结果") : "本次模型推理完成";
  $("run-status").textContent = `${prefix} · ${modelLabel(resultModelId(state.result), state.result.model)} · ${number(state.result.count, 0)} 个保留颗粒${localState.resultLocal ? " · 仅复核，不是本次新推理" : ""}`;
  $("inference-time").textContent = `${localState.resultLocal ? "记录的" : "本次"}推理 ${number(state.result.inference_seconds, 2)} s`;
};

prepareModelRun = async function() {
  if (!localState.connected) throw new Error("请先连接本地模型服务；HTML 本身不包含 PyTorch 模型。");
  await ensureRemoteImage();
  localState.resultLocal = false; localState.source = "";
};

selectComparison = async function(modelId) {
  if (!state.comparison || state.busy) return;
  localState.resultLocal = state.comparison.saved;
  if (localState.resultLocal) localState.source = "已保存的真实对比结果";
  await coreSelectComparison(modelId);
};

async function imageDataURL() {
  if (localState.imageData) return localState.imageData;
  if (!localState.file) throw new Error("原始图像文件不可用，请重新导入图像。");
  localState.imageData = await new Promise((resolve, reject) => {
    const reader = new FileReader(); reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("读取原始图像失败。")); reader.readAsDataURL(localState.file);
  });
  return localState.imageData;
}

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob), link = document.createElement("a");
  link.href = url; link.download = filename; document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

async function exportLocal(filename) {
  if (!state.result || state.busy) return;
  await withBusy("正在导出…", async () => {
    if (filename === "result.json") {
      const result = structuredClone(state.result);
      delete result.downloads; delete result.overlay_url;
      const record = {format: "autosem-offline-v1", filename: state.image.filename, image: await imageDataURL(), result,
        source: localState.source || "本地服务的真实模型推理", note: "Saved inference result for review; not a new inference. Pixel masks are not embedded."};
      if (state.comparison) {
        record.results = Object.fromEntries(Object.entries(state.comparison.runs).map(([id, run]) => [id, run.result]));
        record.reviews = Object.fromEntries(Object.entries(state.comparison.reviews).map(([id, run]) => [id, run.result]));
      }
      saveBlob(new Blob([JSON.stringify(record)], {type: "application/json"}), "autosem-result.json");
    } else if (filename === "measurements.csv") {
      const fields = ["instance_id", "area_px2", "equivalent_diameter_px", "area_nm2", "equivalent_diameter_nm", "centroid_x_px", "centroid_y_px", "touches_border", "excluded", "instrument_annotation"];
      const rows = state.result.instances.map(item => fields.map(field => item[field] ?? "").join(","));
      saveBlob(new Blob(["\ufeff", fields.join(","), "\r\n", rows.join("\r\n"), "\r\n"], {type: "text/csv;charset=utf-8"}), filename);
    } else if (filename === "overlay.png") {
      const output = document.createElement("canvas"); output.width = state.image.width; output.height = state.image.height;
      const context = output.getContext("2d"); context.drawImage(state.base, 0, 0);
      context.lineWidth = 1;
      for (const item of state.result.instances) {
        if (item.excluded && item.instrument_annotation) continue;
        context.strokeStyle = item.excluded ? "#ef5e53" : "#1ed2bc";
        for (const polygon of item.polygons || [item.polygon || []]) {
          context.beginPath(); polygon.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y)); context.closePath(); context.stroke();
        }
      }
      const blob = await new Promise(resolve => output.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("PNG 导出失败。");
      saveBlob(blob, filename);
    } else {
      if (!localState.connected || localState.resultLocal) throw new Error("此记录未嵌入逐像素 mask；请连接服务并重新运行模型后导出。");
      const response = await localFetch(state.result.downloads?.[filename] || `/api/runs/${state.runId}/files/${filename}`);
      if (!response.ok) throw new Error(`下载失败（${response.status}），请确认服务仍保留此任务。`);
      saveBlob(await response.blob(), filename);
    }
  });
}

function validateSavedReview(review, raw, modelId) {
  if (!raw || !Array.isArray(review?.instances) || resultModelId(review) !== modelId
      || review.input?.upload_sha256 !== raw.input?.upload_sha256
      || review.width !== raw.width || review.height !== raw.height || review.content_height !== raw.content_height
      || review.model?.checkpoint_sha256 !== raw.model?.checkpoint_sha256
      || review.calibration?.pixel_size_nm !== raw.calibration?.pixel_size_nm
      || [...new Set([...Object.keys(raw.parameters || {}), ...Object.keys(review.parameters || {})])].some(key => raw.parameters?.[key] !== review.parameters?.[key])) {
    throw new Error("复核记录与对比结果的图像、模型、校准或参数不一致，已拒绝导入。");
  }
}

async function openSavedRecord(record, source) {
  if (record.results && (Object.keys(record.results).length < 2 || Object.keys(record.results).some(id => !modelIds.includes(id)))) throw new Error("对比记录须包含至少两个已知模型的结果。");
  if (!record.result && record.results) record = {...record, result: record.results[modelIds.find(id => record.results[id])]};
  if (typeof record.image !== "string" || !record.image.startsWith("data:image/") || !Array.isArray(record.result?.instances)) throw new Error("文件不包含本工具保存的图像和分析结果。");
  if (!modelIds.includes(resultModelId(record.result))) throw new Error("无法识别记录中的模型。");
  const imageBlob = await (await fetch(record.image)).blob();
  if (record.result.input?.upload_sha256 || record.results) {
    const digest = await crypto.subtle.digest("SHA-256", await imageBlob.arrayBuffer());
    const actual = [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, "0")).join("");
    const results = [record.result, ...Object.values(record.results || {}), ...Object.values(record.reviews || {})];
    if (results.some(result => actual !== result.input?.upload_sha256)) throw new Error("原图 SHA256 与分析记录不一致，已拒绝显示，避免将轮廓套在其他图像上。");
  }
  const image = await loadLocalImage(record.image), result = structuredClone(record.result);
  if (result.width !== image.naturalWidth || result.height !== image.naturalHeight) throw new Error("结果与图像尺寸不一致，无法加载。");
  if (record.reviews && !record.results) throw new Error("复核记录缺少原始模型对比结果。");
  if (record.results) {
    validateSavedReview(result, record.results[resultModelId(result)], resultModelId(result));
    for (const [id, review] of Object.entries(record.reviews || {})) validateSavedReview(review, record.results[id], id);
  }
  showLocalImage(image, record.filename || "saved-image.png");
  state.image.source = {upload_sha256: result.input?.upload_sha256};
  localState.imageData = record.image;
  localState.file = new File([imageBlob], state.image.filename, {type: imageBlob.type});
  localState.source = source;
  state.image.calibration = result.calibration || null;
  const settings = result.parameters || {};
  for (const [id, name] of [["diameter", "diameter"], ["min-size", "min_size"], ["flow-threshold", "flow_threshold"], ["cellprob-threshold", "cellprob_threshold"], ["max-side", "max_side"]]) if (settings[name] !== undefined) $(id).value = settings[name];
  $("invert").checked = Boolean(settings.invert);
  $("content-height").value = result.content_height || image.naturalHeight;
  renderCalibration();
  renderModelStatus();
  receiveResult({image_id: state.image.image_id, run_id: result.run_id || `saved-${Date.now()}`, result});
  if (record.results) {
    const runs = Object.fromEntries(modelIds.filter(id => record.results[id]).map(id => [id, {image_id: state.image.image_id, run_id: record.results[id].run_id || `saved-${id}`, result: record.results[id]}]));
    setComparison(runs, true);
    const modelId = resultModelId(result);
    for (const [id, review] of Object.entries(record.reviews || {})) state.comparison.reviews[id].result = structuredClone(review);
    state.comparison.reviews[modelId] = {image_id: state.image.image_id, run_id: runs[modelId].run_id, result: structuredClone(result)};
    state.runId = runs[modelId].run_id;
  }
  $("stage-subtitle").textContent = `${state.image.filename} · ${source}`;
}

$("backend-url").value = standaloneConfig.defaultBase || "http://127.0.0.1:8787";
$("connect-backend").addEventListener("click", () => refreshStatus());
$("backend-url").addEventListener("input", () => { if (localState.connected) offlineStatus("服务地址已更改，请重新点击连接。"); });
$("load-example").addEventListener("click", () => withBusy("正在打开已保存的真实推理示例…", () => openSavedRecord(standaloneConfig.example, "已保存的真实推理示例")));
for (const [id, filename] of Object.entries(downloadNames)) $(id).addEventListener("click", event => { event.preventDefault(); if ($(id).getAttribute("aria-disabled") !== "true") exportLocal(filename); });
if ($("local-json-file")) $("local-json-file").addEventListener("change", event => {
  const file = event.target.files[0];
  if (file) withBusy("正在读取已保存的记录…", async () => {
    if (file.size > 40 * 1024 * 1024) throw new Error("记录文件不能超过 40 MB。");
    const record = JSON.parse(await file.text());
    if (!["autosem-offline-v1", "sem-detector-offline-v1"].includes(record.format)) throw new Error("请导入本 HTML 导出的分析记录 JSON（含原图）。");
    await openSavedRecord(record, "导入的已保存推理记录");
  });
  event.target.value = "";
});
$("file").accept = ".png,.jpg,.jpeg";
document.querySelector("#drop-zone > span").textContent = "PNG / JPG · 本地打开，无需连接";
document.querySelector("#empty > span").textContent = "导入图像，或打开真实推理示例。";
document.querySelector(".model-tag").textContent = "离线 HTML";
offlineStatus();
renderResult();
