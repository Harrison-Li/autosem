/* Adapted from the SEM app's canvas and calibration workflow. */
"use strict";

const $ = id => document.getElementById(id);
const canvas = $("view"), ctx = canvas.getContext("2d"), wrap = $("canvas-wrap");
const hitCtx = document.createElement("canvas").getContext("2d");
const state = {
  image: null, base: null, status: null, result: null, runId: null, busy: false,
  view: {scale: 1, tx: 0, ty: 0}, line: [], manual: false, exclude: false,
  paths: [], hover: null, page: 0, pendingPoint: null, comparison: null,
};
const pageSize = 40;
const activeModelId = "finetuned_v2";
const modelIds = ["original", "finetuned", "finetuned_v2"];
const imageControls = ["btn-scalebar-detect", "btn-scalebar-manual", "calib-bar-px", "calib-value", "calib-unit", "btn-calib-apply", "pixel-size", "btn-pixel-apply", "diameter", "min-size", "content-height", "flow-threshold", "cellprob-threshold", "max-side", "invert"];
const parameterControls = ["diameter", "min-size", "content-height", "flow-threshold", "cellprob-threshold", "max-side", "invert"];
const downloadNames = {"dl-csv": "measurements.csv", "dl-json": "result.json", "dl-tiff": "labels.tiff", "dl-npy": "labels.npy", "dl-overlay": "overlay.png", "dl-bundle": "bundle.zip"};
const number = (value, digits = 2) => Number.isFinite(value) ? value.toLocaleString("zh-CN", {maximumFractionDigits: digits}) : "—";
const diameterOf = instance => state.result.unit === "nm" ? instance.equivalent_diameter_nm : instance.equivalent_diameter_px;
const areaOf = instance => state.result.unit === "nm" ? instance.area_nm2 : instance.area_px2;

async function api(path, body, method = body === undefined ? "GET" : "POST") {
  const options = {method, credentials: "same-origin", cache: "no-store"};
  if (body !== undefined) {
    options.body = body instanceof FormData ? body : JSON.stringify(body);
    if (!(body instanceof FormData)) options.headers = {"Content-Type": "application/json"};
  }
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("无法连接服务，请检查本地服务是否仍在运行。"); }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail || data?.error;
    const message = typeof detail === "string" ? detail : Array.isArray(detail)
      ? detail.map(item => `${(item.loc || []).slice(1).join(".")}: ${item.msg}`).join("；")
      : `服务返回 ${response.status}，请检查服务日志。`;
    throw new Error(message);
  }
  if (!data) throw new Error("服务未返回有效的 JSON 数据。");
  return data;
}

function error(message) {
  $("error-text").textContent = message;
  $("error").hidden = false;
}

function clearError() { $("error").hidden = true; }

async function withBusy(message, action) {
  if (state.busy) return;
  clearError();
  state.busy = true;
  $("busy-text").textContent = message;
  $("busy").hidden = false;
  updateControls();
  try { await action(); }
  catch (failure) { error(failure.message); }
  finally {
    state.busy = false;
    $("busy").hidden = true;
    updateControls();
  }
}

async function refreshStatus() {
  try {
    state.status = await api("/api/status");
    renderModelStatus();
  } catch (failure) {
    state.status = null;
    $("model-status").textContent = "服务未连接 · 点击重试";
    $("refresh-status").classList.remove("ready");
    $("refresh-status").classList.add("unavailable");
    $("refresh-status").title = failure.message;
  }
  updateControls();
}

function modelStatus(id = activeModelId) {
  return state.status?.models?.[id] || null;
}

function modelLabel(id, metadata = modelStatus(id)) {
  const epoch = metadata?.checkpoint_epoch;
  if (id === "original") return "原始 cyto3 · 未微调";
  const version = id === "finetuned_v2" ? "v2" : "v1";
  return `SEM 微调 cyto3 ${version}${epoch ? ` · epoch ${epoch}` : ""}`;
}

function resultModelId(result) {
  return result?.model?.model_id || (result?.model?.checkpoint_epoch ? "finetuned" : "original");
}

function renderModelStatus() {
  const id = activeModelId, status = modelStatus(), ready = status?.checkpoint_available;
  $("model-detail").textContent = modelLabel(id, status);
  $("model-detail").title = status ? `SHA256 ${status.checkpoint_sha256 || "未提供"}` : "连接服务后显示权重信息";
  if (!state.status) return;
  $("refresh-status").classList.toggle("ready", Boolean(ready));
  $("refresh-status").classList.toggle("unavailable", !ready);
  $("model-status").textContent = ready ? `${modelLabel(id, status)} · ${status.device || "就绪"}` : "所选模型权重不可用";
  $("refresh-status").title = `${modelLabel(id, status)} · SHA256 ${status?.checkpoint_sha256 || "未提供"} · 点击刷新状态`;
}

function updateControls() {
  const enabled = Boolean(state.image) && !state.busy;
  for (const id of imageControls) $(id).disabled = !enabled;
  $("btn-scalebar-detect").disabled = !enabled || state.status?.ocr_available === false;
  $("btn-scalebar-detect").title = state.status?.ocr_available === false ? "RapidOCR 依赖尚未安装；仍可手动校准" : "识别文字与标尺线，核对后应用";
  $("btn-calib-clear").disabled = !enabled || !state.image.calibration;
  $("file").disabled = state.busy;
  $("drop-zone").classList.toggle("disabled", state.busy);
  $("btn-run").disabled = !enabled || !modelStatus()?.checkpoint_available;
  for (const id of modelIds) $("review-" + id).disabled = state.busy || !state.comparison?.runs[id];
  $("btn-exclude-mode").disabled = !state.result || state.busy;
  $("btn-scalebar-manual").setAttribute("aria-pressed", state.manual);
  $("btn-exclude-mode").setAttribute("aria-pressed", state.exclude);
  for (const checkbox of $("instance-table").querySelectorAll("input")) checkbox.disabled = state.busy;
  const pages = Math.ceil((state.result?.instances.length || 0) / pageSize);
  $("table-prev").disabled = state.busy || state.page === 0;
  $("table-next").disabled = state.busy || state.page + 1 >= pages;
  for (const [id, filename] of Object.entries(downloadNames)) {
    const link = $(id), available = Boolean(state.result) && !state.busy;
    link.setAttribute("aria-disabled", !available);
    link.tabIndex = available ? 0 : -1;
    if (available) link.href = state.result.downloads?.[filename] || `/api/runs/${state.runId}/files/${filename}`;
    else link.removeAttribute("href");
  }
  $("export-note").textContent = state.result ? "导出当前校准与剔除后的结果" : "完成分析后可导出";
  canvas.classList.toggle("calibrating", state.manual);
  canvas.classList.toggle("excluding", state.exclude);
  const banner = $("mode-banner");
  banner.hidden = !state.manual && !state.exclude;
  banner.textContent = state.manual
    ? `点击标尺的${state.line.length === 1 ? "第二个" : "第一个"}端点 · Esc 取消`
    : "点击颗粒剔除 / 恢复 · 拖动仍可平移";
}

function clearResult(message) {
  clearComparison();
  state.result = null;
  state.runId = null;
  state.paths = [];
  state.hover = null;
  state.exclude = false;
  state.page = 0;
  $("run-status").textContent = message;
  renderResult();
}

async function upload(file) {
  if (!file || state.busy) return;
  await withBusy("正在导入图像…", async () => {
    const form = new FormData();
    form.append("file", file);
    const info = await api("/api/images", form);
    const image = new Image();
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("图像已上传，但预览加载失败，请重新上传。"));
      image.src = info.image_url;
    });
    state.image = info;
    state.base = image;
    state.line = [];
    state.manual = false;
    state.pendingPoint = null;
    for (const id of ["calib-bar-px", "calib-value", "pixel-size"]) $(id).value = "";
    $("calib-unit").value = "nm";
    $("scalebar-result").hidden = true;
    $("image-meta").textContent = `${info.filename} · ${info.width} × ${info.height} px`;
    $("image-dimensions").textContent = `${info.width} × ${info.height} px`;
    $("content-height").value = info.height;
    $("content-height").max = info.height;
    $("stage-subtitle").textContent = info.filename;
    $("empty").hidden = true;
    clearResult("已导入图像，可校准标尺或直接运行分析");
    renderCalibration();
    fit();
  });
  $("file").value = "";
}

function renderCalibration() {
  const calibration = state.image?.calibration;
  $("calib-current").classList.toggle("calibrated", Boolean(calibration));
  $("calib-current").textContent = calibration
    ? `已应用 · ${number(calibration.pixel_size_nm, 6)} nm/px`
    : "未标定 · 以像素计量";
  if (calibration) $("pixel-size").value = calibration.pixel_size_nm;
}

async function detectScalebar() {
  await withBusy("正在识别标尺线与文字…", async () => {
    const data = await api(`/api/images/${state.image.image_id}/scalebar`, undefined, "POST");
    state.manual = false;
    state.line = [];
    $("calib-bar-px").value = "";
    $("calib-value").value = "";
    $("scalebar-result").hidden = false;
    if (!data.found) {
      $("scalebar-result").textContent = data.message || "未找到可靠的标尺。请手动标出两端并输入标注长度。";
      draw();
      return;
    }
    $("calib-bar-px").value = data.bar_px ?? "";
    if (data.bar_line?.length === 2) {
      state.line = data.bar_line;
    } else if (data.bar_bbox?.length === 4) {
      const [x0, y0, x1, y1] = data.bar_bbox;
      state.line = [[x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]];
    }
    const endpoints = {ticks: "首末刻线中心", capped: "两端帽中心"}[data.bar_kind] || "横线两端";
    const span = `蓝线连接${endpoints}，间距 ${number(data.bar_px, 2)} px。`;
    if (!Number.isFinite(data.value) || !Number.isFinite(data.pixel_size_nm)) {
      $("scalebar-result").textContent = span + (data.message || "请核对端点并填写标注的长度和单位。");
      draw();
      return;
    }
    const units = {um: "µm", "μm": "µm", "µm": "µm", micron: "µm", microns: "µm",
      "微米": "µm", "纳米": "nm", "毫米": "mm", "å": "Å", angstrom: "Å"};
    const rawUnit = (data.unit || "").toLowerCase(), unit = units[rawUnit] || rawUnit;
    const supported = [...$("calib-unit").options].some(option => option.value === unit);
    $("calib-unit").value = supported ? unit : "nm";
    $("calib-value").value = supported ? data.value : data.length_nm;
    $("scalebar-result").textContent = `${span}读数 ${data.text}，换算为 ${number(data.pixel_size_nm, 6)} nm/px。核对后点击应用。`;
    draw();
  });
}

function positive(id, label, integer = false) {
  const value = Number($(id).value);
  if (!Number.isFinite(value) || value <= 0 || (integer && !Number.isInteger(value))) throw new Error(`${label}须为正${integer ? "整数" : "数"}。`);
  return value;
}

async function calibrate(mode) {
  await withBusy("正在更新尺寸测量…", async () => {
    let body;
    if (mode === "clear") body = {clear: true};
    else if (mode === "pixel") body = {pixel_size_nm: positive("pixel-size", "像素尺寸")};
    else body = {bar_px: positive("calib-bar-px", "标尺像素长度"), value: positive("calib-value", "标尺标注长度"), unit: $("calib-unit").value};
    const data = await api(`/api/images/${state.image.image_id}/calibration`, body);
    clearComparison();
    state.image.calibration = data.calibration;
    renderCalibration();
    if (mode === "clear") {
      $("pixel-size").value = "";
      $("scalebar-result").hidden = true;
    } else if (!$("scalebar-result").hidden) {
      $("scalebar-result").textContent = "校准已应用。更改候选数值后，需要再次点击应用。";
    }
    if (state.runId) {
      // The server updates measurements without running the model again.
      state.result = null;
      state.paths = [];
      state.hover = null;
      renderResult();
      const run = await api(`/api/runs/${state.runId}`);
      if (run.status !== "done") throw new Error("校准已保存，但测量结果尚未就绪，请重新查询或运行分析。");
      receiveResult(run);
    }
    draw();
  });
}

function toggleManual() {
  state.manual = !state.manual;
  state.exclude = false;
  if (state.manual) {
    state.line = [];
    $("calib-bar-px").value = "";
    $("scalebar-result").hidden = true;
    canvas.focus({preventScroll: true});
  }
  state.pendingPoint = null;
  updateControls();
  draw();
}

function parameters() {
  const contentHeight = positive("content-height", "保留高度", true);
  if (contentHeight > state.image.height) throw new Error("保留高度不能超过原图高度。");
  const flow = Number($("flow-threshold").value), cellprob = Number($("cellprob-threshold").value);
  if ($("flow-threshold").value === "" || !Number.isFinite(flow) || flow < 0) throw new Error("Flow threshold 须为非负数。");
  if ($("cellprob-threshold").value === "" || !Number.isFinite(cellprob)) throw new Error("Cell probability 须为有限数值。");
  return {diameter: positive("diameter", "预期直径"), min_size: positive("min-size", "最小面积", true),
    flow_threshold: flow, cellprob_threshold: cellprob, invert: $("invert").checked,
    max_side: Number($("max-side").value), content_height: contentHeight};
}

async function prepareModelRun() {}

async function requestModelRun(imageId, settings, modelId) {
  let run = await api(`/api/images/${imageId}/runs`, {...settings, model_id: modelId});
  const deadline = Date.now() + 180000;
  while (run.status === "queued" || run.status === "running") {
    if (Date.now() > deadline) throw new Error("等待推理超过 3 分钟，请检查服务任务状态。");
    $("busy-text").textContent = `${modelLabel(modelId)} · ${run.status === "queued" ? "排队中" : "正在分割颗粒"}…`;
    $("run-status").textContent = $("busy-text").textContent;
    await new Promise(resolve => setTimeout(resolve, 800));
    run = await api(`/api/runs/${run.run_id}`);
  }
  if (run.status !== "done") throw new Error(run.error || "模型未返回完成结果。");
  if (run.image_id !== imageId || resultModelId(run.result) !== modelId) throw new Error("服务返回的图像或模型不匹配，已拒绝显示。");
  return run;
}

async function runModel() {
  await withBusy("正在提交 cyto3 分割任务…", async () => {
    const settings = parameters();
    await prepareModelRun();
    state.manual = false; state.pendingPoint = null;
    clearResult(`正在运行 ${modelLabel(activeModelId)}…`);
    receiveResult(await requestModelRun(state.image.image_id, settings, activeModelId));
  });
  if (!state.result) $("run-status").textContent = "未取得分析结果，请检查错误提示后重试";
}

function clearComparison() {
  state.comparison = null;
  $("model-comparison").hidden = true;
}

function setComparison(runs, saved) {
  const ids = Object.keys(runs), reference = runs[ids[0]]?.result;
  const compatible = ids.length >= 2 && ids.every(id => {
    const run = runs[id], result = run?.result;
    return modelIds.includes(id) && result && resultModelId(result) === id
      && run.image_id === state.image.image_id
      && result.width === state.image.width && result.height === state.image.height
      && result.content_height === reference.content_height
      && result.input?.upload_sha256 && result.input.upload_sha256 === state.image.source?.upload_sha256
      && result.calibration?.pixel_size_nm === state.image.calibration?.pixel_size_nm
      && Array.isArray(result.instances) && result.instances.every(item => Boolean(item.excluded) === Boolean(item.instrument_annotation))
      && parameterControls.every(control => {
        const name = {"min-size": "min_size", "content-height": "content_height", "flow-threshold": "flow_threshold", "cellprob-threshold": "cellprob_threshold", "max-side": "max_side"}[control] || control;
        return reference.parameters?.[name] === result.parameters?.[name];
      });
  });
  if (!compatible) {
    throw new Error("各组结果的图像、模型、参数或复核状态不一致，无法显示为同条件对比。");
  }
  state.comparison = {runs: structuredClone(runs), reviews: structuredClone(runs), saved};
  renderComparison();
}

function renderComparison() {
  const comparison = state.comparison;
  $("model-comparison").hidden = !comparison;
  if (!comparison || !state.base) return;
  $("comparison-note").textContent = `${comparison.saved ? "已保存的真实对比，不是本次新推理。" : ""}以下为未经人工剔除的模型结果；颗粒数差异不等同于准确率。点击下方按钮可分别复核和导出。`;
  document.querySelector(".comparison-grid").classList.toggle("three-models", Object.keys(comparison.runs).length === 3);
  for (const id of modelIds) {
    const result = comparison.runs[id]?.result, label = $("comparison-" + id + "-label"), output = $("comparison-" + id + "-canvas");
    label.closest(".comparison-card").hidden = !result;
    if (!result) continue;
    label.textContent = modelLabel(id, result.model);
    label.title = `SHA256 ${result.model?.checkpoint_sha256 || "未提供"}`;
    $("comparison-" + id + "-metrics").textContent = `${number(result.count, 0)} 个颗粒 · 中位直径 ${number(result.median_diameter)} ${result.unit} · 覆盖率 ${number(result.coverage * 100, 1)}%`;
    output.width = result.width; output.height = result.height;
    output.style.aspectRatio = `${result.width} / ${result.height}`;
    const c = output.getContext("2d"); c.drawImage(state.base, 0, 0, output.width, output.height);
    c.strokeStyle = {original: "#71d6ff", finetuned: "#ffcc75", finetuned_v2: "#a4efb0"}[id]; c.lineWidth = Math.max(1, result.width / 650);
    for (const instance of result.instances) {
      if (instance.excluded) continue;
      for (const polygon of instance.polygons || [instance.polygon || []]) {
        c.beginPath(); polygon.forEach(([x, y], index) => index ? c.lineTo(x, y) : c.moveTo(x, y)); c.closePath(); c.stroke();
      }
    }
    if (result.content_height < result.height) {
      c.fillStyle = "#1822318c"; c.fillRect(0, result.content_height, result.width, result.height - result.content_height);
    }
  }
}

async function selectComparison(modelId) {
  if (!state.comparison?.runs[modelId] || state.busy) return;
  await withBusy("正在打开所选模型的复核结果…", async () => {
    const {runs, reviews, saved} = state.comparison;
    const run = saved ? structuredClone(reviews[modelId]) : await api(`/api/runs/${runs[modelId].run_id}`);
    if (run.status && run.status !== "done") throw new Error("该模型结果未就绪。");
    receiveResult(run);
  });
}

function receiveResult(run) {
  if (run.image_id !== state.image.image_id) throw new Error("返回结果与当前图像不一致，已拒绝显示。");
  state.runId = run.run_id;
  state.result = run.result;
  const modelId = resultModelId(state.result);
  if (state.comparison?.runs[modelId]?.run_id === run.run_id) state.comparison.reviews[modelId] = structuredClone(run);
  state.paths = state.result.instances.map(instance => {
    const path = new Path2D();
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    for (const polygon of instance.polygons || [instance.polygon || []]) {
      polygon.forEach(([x, y], index) => {
        if (index) path.lineTo(x, y); else path.moveTo(x, y);
        bounds[0] = Math.min(bounds[0], x); bounds[1] = Math.min(bounds[1], y);
        bounds[2] = Math.max(bounds[2], x); bounds[3] = Math.max(bounds[3], y);
      });
      path.closePath();
    }
    return {instance, path, bounds};
  });
  state.page = Math.min(state.page, Math.max(0, Math.ceil(state.result.instances.length / pageSize) - 1));
  $("run-status").textContent = `${modelLabel(resultModelId(state.result), state.result.model)} · ${number(state.result.count, 0)} 个保留颗粒 · 可复核并导出`;
  renderResult();
}

async function toggleInstance(instanceId) {
  if (!state.result || state.busy) return;
  await withBusy("正在更新颗粒选择…", async () => {
    const excluded = new Set(state.result.instances.filter(instance => instance.excluded).map(instance => instance.instance_id));
    if (excluded.has(instanceId)) excluded.delete(instanceId); else excluded.add(instanceId);
    const run = await api(`/api/runs/${state.runId}/exclude`, {instance_ids: [...excluded].sort((a, b) => a - b)});
    receiveResult(run);
  });
  // Restore checkbox state if the server rejected the change.
  renderTable();
  updateControls();
}

function renderResult() {
  const result = state.result, unit = result?.unit || (state.image?.calibration ? "nm" : "px");
  $("result-model").hidden = !result;
  $("result-model").textContent = result ? `当前复核 / 导出：${modelLabel(resultModelId(result), result.model)}` : "";
  $("result-model").title = result ? `SHA256 ${result.model?.checkpoint_sha256 || "未提供"}` : "";
  $("count").textContent = result ? number(result.count, 0) : "—";
  const marks = result?.instances.filter(item => item.instrument_annotation && item.excluded).length || 0;
  $("count-note").textContent = result ? `原始 ${number(result.raw_count, 0)} · 已剔除 ${number(result.excluded_count, 0)}${marks ? `（含 ${marks} 个标尺或文字标记）` : ""}` : "等待分析";
  $("inspect-hint").textContent = marks ? "疑似标尺或仪器文字的实例标为“标记”，勾选可恢复计数。" : "在图中查看颗粒，或在下表取消勾选以剔除。";
  $("border-count").textContent = result ? number(result.border_count, 0) : "—";
  $("median").textContent = result ? number(result.median_diameter) : "—";
  $("median-unit").textContent = unit === "nm" ? "nm · 已标定" : "px · 未标定";
  $("coverage").textContent = result && Number.isFinite(result.coverage) ? `${number(result.coverage * 100, 1)}%` : "—";
  $("inference-time").textContent = result ? `模型推理 ${number(result.inference_seconds, 2)} s` : "—";
  $("hist-unit").textContent = `等效圆直径 / ${unit}`;
  $("diameter-heading").textContent = `直径 / ${unit}`;
  $("area-heading").textContent = `面积 / ${unit}²`;
  $("table-count").textContent = `${number(result?.instances.length || 0, 0)} 个实例`;
  renderTable();
  drawHistogram();
  updateControls();
  draw();
}

function renderTable() {
  const table = $("instance-table");
  table.replaceChildren();
  const instances = state.result?.instances || [];
  if (!instances.length) {
    const row = table.insertRow(), cell = row.insertCell();
    cell.colSpan = 5; cell.className = "table-empty";
    cell.textContent = state.result ? "没有检出颗粒，可调整直径或模型参数后重试" : "分析结果将在这里显示";
    $("table-page").textContent = "—";
    return;
  }
  for (const instance of instances.slice(state.page * pageSize, (state.page + 1) * pageSize)) {
    const row = table.insertRow();
    row.classList.toggle("excluded", instance.excluded);
    row.dataset.instance = instance.instance_id;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox"; checkbox.checked = !instance.excluded; checkbox.disabled = state.busy;
    checkbox.setAttribute("aria-label", `保留颗粒 ${instance.instance_id}`);
    checkbox.addEventListener("change", () => toggleInstance(instance.instance_id));
    row.insertCell().append(checkbox);
    const idLabel = instance.instrument_annotation ? `${instance.instance_id} · 标记` : instance.instance_id;
    for (const value of [idLabel, number(diameterOf(instance)), number(areaOf(instance)), instance.touches_border ? "是" : "—"]) row.insertCell().textContent = value;
    row.addEventListener("pointerenter", () => {state.hover = instance.instance_id; describeInstance(instance); draw();});
    row.addEventListener("pointerleave", () => {state.hover = null; draw();});
  }
  $("table-page").textContent = `${state.page + 1} / ${Math.ceil(instances.length / pageSize)}`;
}

function drawHistogram() {
  const hist = $("hist"), rect = hist.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  hist.width = Math.round(rect.width * dpr); hist.height = Math.round(rect.height * dpr);
  const c = hist.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0);
  const width = rect.width, height = rect.height;
  c.clearRect(0, 0, width, height); c.font = "10px sans-serif";
  const histogram = state.result?.histogram;
  if (!histogram?.counts.length || !histogram.counts.some(value => value > 0)) {
    c.fillStyle = "#98a3b3"; c.textAlign = "center";
    c.fillText(state.result ? "没有可统计的颗粒" : "分析完成后显示粒径分布", width / 2, height / 2);
    return;
  }
  const {edges, counts} = histogram, left = 32, right = 12, top = 14, bottom = 28;
  const graphWidth = width - left - right, graphHeight = height - top - bottom, max = Math.max(...counts);
  c.lineWidth = 1;
  for (let tick = 0; tick <= 2; tick++) {
    const value = Math.round(max * tick / 2), y = top + graphHeight * (1 - value / max);
    c.strokeStyle = "#edf0f5"; c.beginPath(); c.moveTo(left, y); c.lineTo(width - right, y); c.stroke();
    c.fillStyle = "#8a97aa"; c.textAlign = "right"; c.fillText(number(value, 0), left - 6, y + 3);
  }
  const binWidth = graphWidth / counts.length;
  c.fillStyle = "#7d9ae7";
  counts.forEach((count, index) => {
    const h = graphHeight * count / max;
    c.fillRect(left + index * binWidth + 1, top + graphHeight - h, Math.max(.5, binWidth - 2), h);
  });
  c.fillStyle = "#8a97aa";
  for (const [index, align] of [[0, "left"], [Math.floor(edges.length / 2), "center"], [edges.length - 1, "right"]]) {
    const x = left + (index / (edges.length - 1)) * graphWidth;
    c.textAlign = align; c.fillText(number(edges[index], 1), x, height - 9);
  }
}

function resize() {
  const rect = wrap.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
  draw(); drawHistogram();
}

function fit() {
  if (!state.base) return;
  const rect = wrap.getBoundingClientRect();
  state.view.scale = Math.min(rect.width / state.image.width, rect.height / state.image.height) * .94;
  state.view.tx = (rect.width - state.image.width * state.view.scale) / 2;
  state.view.ty = (rect.height - state.image.height * state.view.scale) / 2;
  draw();
}

function zoomAt(factor, x, y) {
  if (!state.base) return;
  const view = state.view, next = Math.min(60, Math.max(.01, view.scale * factor)), ratio = next / view.scale;
  view.tx = x - (x - view.tx) * ratio; view.ty = y - (y - view.ty) * ratio; view.scale = next;
  draw();
}

function imagePoint(event) {
  const rect = canvas.getBoundingClientRect(), view = state.view;
  return [(event.clientX - rect.left - view.tx) / view.scale, (event.clientY - rect.top - view.ty) / view.scale];
}

function hiddenMark(instance) {
  return instance.instrument_annotation && instance.excluded && !state.exclude;
}

function hitInstance([x, y]) {
  for (const item of state.paths) {
    if (hiddenMark(item.instance)) continue;
    const [x0, y0, x1, y1] = item.bounds;
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1 && hitCtx.isPointInPath(item.path, x, y)) return item.instance;
  }
  return null;
}

function describeInstance(instance) {
  if (!instance) {
    $("hover-info").textContent = "拖动平移 · 滚轮缩放 · F 适应窗口";
    return;
  }
  $("hover-info").textContent = `#${instance.instance_id} · 直径 ${number(diameterOf(instance))} ${state.result.unit}${instance.instrument_annotation ? " · 疑似标尺或仪器文字" : ""}${instance.excluded ? " · 已剔除" : ""}${instance.touches_border ? " · 边界颗粒" : ""}`;
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.base) return;
  const {scale, tx, ty} = state.view;
  ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * tx, dpr * ty);
  ctx.imageSmoothingEnabled = scale < 2.5;
  ctx.drawImage(state.base, 0, 0, state.image.width, state.image.height);
  if ($("show-results").checked) {
    for (const {instance, path} of state.paths) {
      if (hiddenMark(instance)) continue;
      ctx.lineWidth = (state.hover === instance.instance_id ? 2.5 : 1.2) / scale;
      ctx.strokeStyle = instance.excluded ? "#ff8b8b" : state.hover === instance.instance_id ? "#fff1a0" : "#71d6ff";
      ctx.fillStyle = instance.excluded ? "#dd596722" : state.hover === instance.instance_id ? "#ffe17555" : "#55baff16";
      ctx.setLineDash(instance.excluded ? [4 / scale, 3 / scale] : []);
      ctx.fill(path); ctx.stroke(path);
    }
    ctx.setLineDash([]);
  }
  const contentHeight = Number($("content-height").value);
  if (contentHeight > 0 && contentHeight < state.image.height) {
    ctx.fillStyle = "#1822318c"; ctx.fillRect(0, contentHeight, state.image.width, state.image.height - contentHeight);
    ctx.strokeStyle = "#f7ce82"; ctx.lineWidth = 1.5 / scale; ctx.setLineDash([6 / scale, 4 / scale]);
    ctx.beginPath(); ctx.moveTo(0, contentHeight); ctx.lineTo(state.image.width, contentHeight); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const screen = ([x, y]) => [x * scale + tx, y * scale + ty];
  if ($("show-results").checked && $("show-ids").checked) {
    ctx.font = "10px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const {instance} of state.paths) {
      if (hiddenMark(instance)) continue;
      const [x, y] = screen([instance.centroid_x_px, instance.centroid_y_px]);
      if (x < 0 || y < 0 || x > canvas.clientWidth || y > canvas.clientHeight) continue;
      const label = String(instance.instance_id), width = ctx.measureText(label).width + 6;
      ctx.fillStyle = "#13223ac4"; ctx.fillRect(x - width / 2, y - 7, width, 14);
      ctx.fillStyle = instance.excluded ? "#ffb4b4" : "#d8f3ff"; ctx.fillText(label, x, y);
    }
  }
  const points = [...state.line];
  if (state.manual && points.length === 1 && state.pendingPoint) points.push(state.pendingPoint);
  if (points.length) {
    ctx.strokeStyle = "#4c9cff"; ctx.fillStyle = "#fff"; ctx.lineWidth = 2;
    const screenPoints = points.map(screen);
    ctx.beginPath(); screenPoints.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
    for (const [x, y] of screenPoints) {ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();}
    if (points.length === 2) {
      const label = `${number(Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]), 1)} px`;
      const [x, y] = screenPoints[0]; ctx.font = "11px sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillStyle = "#173762df"; ctx.fillRect(x - 4, y - 24, ctx.measureText(label).width + 8, 17);
      ctx.fillStyle = "#fff"; ctx.fillText(label, x, y - 9);
    }
  }
  $("zoom-label").textContent = `${number(scale * 100, 0)}%`;
}

let pointer = null;
canvas.addEventListener("pointerdown", event => {
  if (!state.base || state.busy || event.button !== 0) return;
  canvas.focus({preventScroll: true});
  pointer = {id: event.pointerId, x: event.clientX, y: event.clientY, moved: false};
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", event => {
  if (!state.base) return;
  if (pointer && pointer.id === event.pointerId && (pointer.moved || Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) > 4)) {
    pointer.moved = true;
    state.view.tx += event.clientX - pointer.x; state.view.ty += event.clientY - pointer.y;
    pointer.x = event.clientX; pointer.y = event.clientY;
    canvas.classList.add("panning"); draw(); return;
  }
  const point = imagePoint(event);
  state.pendingPoint = point;
  const instance = state.manual ? null : hitInstance(point);
  state.hover = instance?.instance_id ?? null;
  describeInstance(instance);
  draw();
});
canvas.addEventListener("pointerup", event => {
  if (!pointer || pointer.id !== event.pointerId) return;
  const clicked = !pointer.moved;
  pointer = null; canvas.classList.remove("panning");
  canvas.releasePointerCapture(event.pointerId);
  if (!clicked || state.busy) return;
  const point = imagePoint(event), [x, y] = point;
  if (x < 0 || y < 0 || x > state.image.width || y > state.image.height) return;
  if (state.manual) {
    state.line.push(point);
    if (state.line.length === 2) {
      const [a, b] = state.line, length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (length < 1) {state.line.pop(); error("两端距离小于 1 px，请放大图像后重新选择第二个端点。"); return;}
      $("calib-bar-px").value = length.toFixed(3);
      state.manual = false;
      $("scalebar-result").hidden = false;
      $("scalebar-result").textContent = `已选线段 ${number(length, 3)} px。请输入它代表的长度与单位，然后点击应用。`;
      $("calib-value").focus({preventScroll: true});
    }
    updateControls(); draw();
  } else {
    const instance = hitInstance(point);
    if (instance && state.exclude) toggleInstance(instance.instance_id);
    else if (instance) {
      state.hover = instance.instance_id;
      state.page = Math.floor(state.result.instances.findIndex(item => item.instance_id === instance.instance_id) / pageSize);
      renderTable(); updateControls(); describeInstance(instance);
      const row = $("instance-table").querySelector(`[data-instance="${instance.instance_id}"]`);
      row?.classList.add("selected"); draw();
    }
  }
});
function cancelPointer() {pointer = null; canvas.classList.remove("panning");}
canvas.addEventListener("pointercancel", cancelPointer);
canvas.addEventListener("lostpointercapture", cancelPointer);
canvas.addEventListener("pointerleave", () => {if (!pointer) {state.hover = null; state.pendingPoint = null; describeInstance(null); draw();}});
canvas.addEventListener("wheel", event => {
  if (!state.base) return;
  event.preventDefault();
  const rect = canvas.getBoundingClientRect();
  zoomAt(Math.exp(-event.deltaY * .0015), event.clientX - rect.left, event.clientY - rect.top);
}, {passive: false});
canvas.addEventListener("contextmenu", event => event.preventDefault());

$("file").addEventListener("change", event => upload(event.target.files[0]));
for (const name of ["dragenter", "dragover"]) $("drop-zone").addEventListener(name, event => {event.preventDefault(); if (!state.busy) $("drop-zone").classList.add("dragover");});
$("drop-zone").addEventListener("dragleave", () => $("drop-zone").classList.remove("dragover"));
$("drop-zone").addEventListener("drop", event => {event.preventDefault(); $("drop-zone").classList.remove("dragover"); upload(event.dataTransfer.files[0]);});
$("refresh-status").addEventListener("click", () => refreshStatus());
$("dismiss-error").addEventListener("click", clearError);
$("btn-scalebar-detect").addEventListener("click", () => detectScalebar());
$("btn-scalebar-manual").addEventListener("click", toggleManual);
$("btn-calib-apply").addEventListener("click", () => calibrate("bar"));
$("btn-pixel-apply").addEventListener("click", () => calibrate("pixel"));
$("btn-calib-clear").addEventListener("click", () => calibrate("clear"));
$("btn-run").addEventListener("click", () => runModel());
for (const id of modelIds) $("review-" + id).addEventListener("click", () => selectComparison(id));
$("btn-fit").addEventListener("click", fit);
$("btn-zoom-in").addEventListener("click", () => zoomAt(1.35, canvas.clientWidth / 2, canvas.clientHeight / 2));
$("btn-zoom-out").addEventListener("click", () => zoomAt(1 / 1.35, canvas.clientWidth / 2, canvas.clientHeight / 2));
$("btn-exclude-mode").addEventListener("click", () => {state.exclude = !state.exclude; state.manual = false; updateControls(); draw();});
for (const id of ["show-results", "show-ids"]) $(id).addEventListener("change", draw);
for (const id of parameterControls) $(id).addEventListener("input", () => {
  clearComparison();
  if (state.result || state.runId) clearResult("参数已更改，请重新运行分析");
  draw();
});
for (const id of ["calib-bar-px", "calib-value", "calib-unit"]) $(id).addEventListener("input", () => {
  if (!state.image) return;
  if (id === "calib-bar-px") {state.line = []; draw();}
  $("scalebar-result").hidden = false;
  $("scalebar-result").textContent = "候选数值已更改，点击应用后才会更新尺寸测量。";
});
$("table-prev").addEventListener("click", () => {state.page--; renderTable(); updateControls();});
$("table-next").addEventListener("click", () => {state.page++; renderTable(); updateControls();});
document.addEventListener("keydown", event => {
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(event.target.tagName)) return;
  if (event.key.toLowerCase() === "f") {event.preventDefault(); fit();}
  if (event.key === "Escape") {state.manual = false; state.exclude = false; state.pendingPoint = null; updateControls(); draw();}
});
new ResizeObserver(resize).observe(wrap);
new ResizeObserver(drawHistogram).observe($("hist"));
refreshStatus(); renderResult();
