"""Standalone cyto3 segmentation, scale calibration, inspection and export."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
import uuid
import weakref
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from autosem.utils.paths import DEFAULT_CHECKPOINT, ROOT
from autosem.engine.inference import CytoEngine
from autosem.data.images import ImageContentError, decode_image
from autosem.engine.segmentation import RunOptions, segment_image
from autosem.engine.measurement import describe_instances, filtered_labels, measurements_csv, overlay_bytes, summarize
from autosem.engine.scalebar import UNIT_TO_NM, detect_scale_bar

RUNTIME = Path(os.environ.get("SEM_RUNTIME_DIR", ROOT / "runtime")).resolve()
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 25 * 1024 * 1024
ENGINE = CytoEngine(DEFAULT_CHECKPOINT)
STATE_LOCK = threading.RLock()
COMPUTE_SLOTS = threading.BoundedSemaphore(3)
OCR_LOCK = threading.Lock()
IMAGES: dict[str, ImageRecord] = {}
RUNS: dict[str, RunRecord] = {}


@dataclass
class ImageRecord:
    image_id: str
    owner: str
    filename: str
    rgb: np.ndarray
    directory: Path
    source: dict
    calibration: dict | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    def info(self) -> dict:
        height, width = self.rgb.shape[:2]
        return {"image_id": self.image_id, "filename": self.filename, "width": width, "height": height,
                "image_url": f"/api/images/{self.image_id}/original.png", "calibration": self.calibration,
                "source": self.source}


@dataclass
class RunRecord:
    run_id: str
    image: ImageRecord
    parameters: dict
    status: str = "queued"
    error: str | None = None
    labels: np.ndarray | None = None
    rows: list[dict] = field(default_factory=list)
    excluded: set[int] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    revision: int = 0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="autosem", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError):
    return JSONResponse({"detail": [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]}, status_code=422)


@app.middleware("http")
async def session(request: Request, call_next):
    origin = request.headers.get("origin")
    html_client = origin == "null" and request.url.path.startswith("/api/")
    cors = {"Access-Control-Allow-Origin": "null", "Vary": "Origin", "Cache-Control": "private, no-store"} if html_client else {}
    if html_client:
        if request.method == "OPTIONS":
            method = request.headers.get("access-control-request-method")
            headers = {name.strip().lower() for name in request.headers.get("access-control-request-headers", "").split(",") if name.strip()}
            allowed = {"authorization", "x-sem-session", "content-type"}
            if method not in ("GET", "POST") or not headers.issubset(allowed):
                return JSONResponse({"detail": "不允许此跨站请求"}, status_code=403, headers=cors)
            cors.update({"Access-Control-Allow-Methods": "GET, POST", "Access-Control-Allow-Headers": "Authorization, X-SEM-Session, Content-Type",
                         "Access-Control-Max-Age": "600"})
            if request.headers.get("access-control-request-private-network") == "true":
                cors["Access-Control-Allow-Private-Network"] = "true"
            return Response(status_code=204, headers=cors)
        authorization = request.headers.get("authorization", "")
        if not authorization.startswith("Bearer "):
            return JSONResponse({"detail": "HTML 访问凭据缺失，请重新导出 HTML"}, status_code=403, headers=cors)
        token_file = Path(os.environ.get("SEM_HTML_TOKEN_FILE", ROOT / "runtime/deployment/html-token"))
        try:
            token = token_file.read_text().strip()
        except OSError:
            return JSONResponse({"detail": "服务器尚未配置 HTML 访问，请重新导出 HTML 并重启服务"}, status_code=503, headers=cors)
        if not token or not secrets.compare_digest(authorization[7:].encode(), token.encode()):
            return JSONResponse({"detail": "HTML 访问凭据已失效，请重新导出 HTML"}, status_code=403, headers=cors)
        owner = request.headers.get("x-sem-session", "")
        if not re.fullmatch(r"[0-9a-f]{64}", owner):
            return JSONResponse({"detail": "HTML 会话标识无效，请重新打开页面"}, status_code=400, headers=cors)
        new_session = False
    elif origin and (request.url.path.startswith("/api/") or request.method not in ("GET", "HEAD", "OPTIONS")):
        parsed = urlsplit(origin)
        if (parsed.scheme, parsed.netloc) != (request.url.scheme, request.headers.get("host")):
            return JSONResponse({"detail": "不允许跨站提交"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > MAX_UPLOAD + 65536):
            return JSONResponse({"detail": "上传不能超过 25 MB"}, status_code=413, headers=cors)
    if not html_client:
        owner = request.cookies.get("sem_session", "")
        new_session = not re.fullmatch(r"[0-9a-f]{64}", owner)
        if new_session:
            owner = secrets.token_hex(32)
    request.state.owner = owner
    response = await call_next(request)
    response.headers.update(cors)
    if new_session:
        response.set_cookie("sem_session", owner, httponly=True, samesite="strict", secure=request.url.scheme == "https")
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


def get_image(image_id: str, request: Request) -> ImageRecord:
    with STATE_LOCK:
        record = IMAGES.get(image_id)
    if record is None or record.owner != request.state.owner:
        raise HTTPException(404, "图像不存在或会话已结束，请重新上传")
    return record


def get_run(run_id: str, request: Request) -> RunRecord:
    with STATE_LOCK:
        run = RUNS.get(run_id)
    if run is None or run.image.owner != request.state.owner:
        raise HTTPException(404, "分析记录不存在")
    return run


def run_payload(run: RunRecord) -> dict:
    with run.image.lock:
        payload = {"run_id": run.run_id, "image_id": run.image.image_id, "status": run.status}
        if run.error:
            payload["error"] = run.error
        if run.status != "done":
            return payload
        height, width = run.labels.shape
        result = summarize(run.rows, run.excluded, run.image.calibration, width, run.parameters["content_height"])
        names = ("measurements.csv", "result.json", "labels.tiff", "labels.npy", "overlay.png", "original.png", "bundle.zip")
        urls = {name: f"/api/runs/{run.run_id}/files/{name}" for name in names}
        result.update({"model": run.metadata, "parameters": run.parameters, "width": width, "height": height,
                       "content_height": run.parameters["content_height"], "inference_seconds": run.metadata["inference_seconds"],
                       "overlay_url": urls["overlay.png"] + f"?revision={run.revision}", "downloads": urls,
                       "input": run.image.source, "created_at": run.created, "run_id": run.run_id,
                       "measurement_definition": "2D projected area-equivalent circle diameter; includes border particles",
                       "mask_convention": "uint32, background=0, original pixel coordinates; printed pixels clipped from mixed specimen IDs; excluded IDs set to 0 in exported labels"})
        payload["result"] = result
        return payload


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    model = ENGINE.status()
    epoch = model.get("checkpoint_epoch")
    label = f"SEM 微调 v2（epoch {epoch}）" if epoch is not None else "SEM 微调 v2"
    return {**model, "models": {"finetuned_v2": {**model, "configured": True, "label": label}},
            "default_model_id": "finetuned_v2",
            "ocr_available": importlib.util.find_spec("rapidocr_onnxruntime") is not None}


@app.post("/api/images", status_code=201)
async def upload(request: Request, file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD + 1)
    await file.close()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "上传不能超过 25 MB")
    try:
        rgb, source = decode_image(data)
    except ImageContentError as error:
        raise HTTPException(422, str(error)) from error
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    with STATE_LOCK:
        owned = [image for image in IMAGES.values() if image.owner == request.state.owner]
        oldest = owned[0] if len(owned) >= 12 else None
        if len(IMAGES) >= 48 and oldest is None:
            raise HTTPException(429, "图像会话已满，请稍后重试或重启本地服务")
        image_id = uuid.uuid4().hex
        directory = RUNTIME / image_id
        directory.mkdir(parents=True)
        Image.fromarray(rgb).save(directory / "original.png")
        record = ImageRecord(image_id, request.state.owner, Path(file.filename or "image").name, rgb, directory, source)
        if oldest is not None:
            del IMAGES[oldest.image_id]
            for run_id in [key for key, run in RUNS.items() if run.image is oldest]:
                del RUNS[run_id]
            # In-flight inference and exports can finish using their image directory.
            weakref.finalize(oldest, shutil.rmtree, oldest.directory)
        IMAGES[image_id] = record
    return record.info()


@app.get("/api/images/{image_id}")
def image_info(image_id: str, request: Request):
    return get_image(image_id, request).info()


@app.get("/api/images/{image_id}/original.png")
def original(image_id: str, request: Request):
    record = get_image(image_id, request)
    return Response((record.directory / "original.png").read_bytes(), media_type="image/png")


@app.post("/api/images/{image_id}/scalebar")
def detect(image_id: str, request: Request):
    record = get_image(image_id, request)
    with OCR_LOCK:
        return detect_scale_bar(record.rgb)


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixel_size_nm: FiniteFloat | None = Field(default=None, gt=0, le=1e9)
    bar_px: FiniteFloat | None = Field(default=None, gt=0)
    value: FiniteFloat | None = Field(default=None, gt=0, le=1e12)
    unit: str | None = None
    clear: bool = False


@app.post("/api/images/{image_id}/calibration")
def calibrate(image_id: str, options: Calibration, request: Request):
    record = get_image(image_id, request)
    if options.clear:
        calibration = None
    elif options.pixel_size_nm is not None:
        calibration = {"pixel_size_nm": options.pixel_size_nm, "source": "manual_nm_per_pixel"}
    elif options.bar_px is not None and options.value is not None and options.unit is not None:
        factor = UNIT_TO_NM.get(options.unit.lower())
        if factor is None:
            raise HTTPException(422, "不支持的长度单位")
        if options.bar_px > math.hypot(*record.rgb.shape[:2]):
            raise HTTPException(422, "标尺像素长度不能超过图像对角线")
        scale = options.value * factor / options.bar_px
        if not math.isfinite(scale) or not 0 < scale <= 1e9:
            raise HTTPException(422, "标定换算超出有效范围")
        calibration = {"pixel_size_nm": scale, "source": "user_confirmed_scalebar", "bar_px": options.bar_px,
                       "value": options.value, "unit": options.unit}
    else:
        raise HTTPException(422, "填写 nm/px 或完整的标尺像素长度、数值与单位")
    with record.lock:
        record.calibration = calibration
    return {"calibration": calibration}


def infer(run: RunRecord):
    try:
        with run.image.lock:
            run.status = "running"
        rgb = run.image.rgb
        content_height = run.parameters["content_height"]
        full, cleaned, annotation_ids, metadata = segment_image(rgb, ENGINE, run.parameters)
        rows = describe_instances(cleaned, content_height)
        for row in rows:
            row["instrument_annotation"] = row["instance_id"] in annotation_ids
        path = run.image.directory / run.run_id
        path.mkdir()
        np.save(path / "raw_labels.npy", full, allow_pickle=False)
        metadata["model_id"] = run.parameters["model_id"]
        with run.image.lock:
            run.labels, run.rows, run.metadata = cleaned, rows, metadata
            run.excluded = annotation_ids
            run.status = "done"
    except Exception as error:
        with run.image.lock:
            run.error = f"{type(error).__name__}: {error}"
            run.status = "error"
    finally:
        COMPUTE_SLOTS.release()


@app.post("/api/images/{image_id}/runs", status_code=202)
def create_run(image_id: str, options: RunOptions, request: Request):
    record = get_image(image_id, request)
    try:
        content_height = options.analysis_height(*record.rgb.shape[:2])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not ENGINE.status()["checkpoint_available"]:
        raise HTTPException(503, "缺少 SEM 微调模型权重，请检查 weights 目录")
    with STATE_LOCK:
        if IMAGES.get(image_id) is not record:
            raise HTTPException(404, "图像已移除，请重新上传")
        if sum(run.image is record for run in RUNS.values()) >= 12:
            raise HTTPException(429, "每幅图像最多保留 12 次分析")
        if not COMPUTE_SLOTS.acquire(blocking=False):
            raise HTTPException(429, "分析队列已满，请等待当前任务结束")
        params = options.model_dump()
        params["content_height"] = content_height
        run = RunRecord(uuid.uuid4().hex, record, params)
        RUNS[run.run_id] = run
        threading.Thread(target=infer, args=(run,), daemon=True).start()
    return {"run_id": run.run_id, "status": "queued"}


@app.get("/api/runs/{run_id}")
def run_info(run_id: str, request: Request):
    return run_payload(get_run(run_id, request))


class Exclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instance_ids: list[int] = Field(max_length=100000)


@app.post("/api/runs/{run_id}/exclude")
def exclude(run_id: str, options: Exclusion, request: Request):
    run = get_run(run_id, request)
    with run.image.lock:
        if run.status != "done":
            raise HTTPException(409, "分析尚未完成")
        excluded = set(options.instance_ids)
        if not excluded.issubset({row["instance_id"] for row in run.rows}):
            raise HTTPException(422, "剔除列表包含不存在的实例 ID")
        run.excluded = excluded
        run.revision += 1
    return run_payload(run)


def export_file(run: RunRecord, name: str) -> tuple[bytes, str]:
    result = run_payload(run)["result"]
    if name == "result.json":
        return json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode(), "application/json"
    if name == "measurements.csv":
        return measurements_csv(result["instances"]), "text/csv; charset=utf-8"
    if name == "original.png":
        return (run.image.directory / "original.png").read_bytes(), "image/png"
    if name == "overlay.png":
        return overlay_bytes(run.image.rgb, result["instances"]), "image/png"
    if name in ("labels.npy", "labels.tiff"):
        labels = filtered_labels(run.labels, run.excluded)
        buffer = io.BytesIO()
        if name.endswith(".npy"):
            np.save(buffer, labels, allow_pickle=False)
            return buffer.getvalue(), "application/octet-stream"
        import tifffile
        tifffile.imwrite(buffer, labels, metadata={"axes": "YX"})
        return buffer.getvalue(), "image/tiff"
    if name == "bundle.zip":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in ("result.json", "measurements.csv", "labels.tiff", "labels.npy", "overlay.png", "original.png"):
                archive.writestr(filename, export_file(run, filename)[0])
        return buffer.getvalue(), "application/zip"
    raise HTTPException(404, "文件不存在")


@app.get("/api/runs/{run_id}/files/{name}")
def download(run_id: str, name: str, request: Request):
    run = get_run(run_id, request)
    with run.image.lock:
        if run.status != "done":
            raise HTTPException(409, "分析尚未完成")
        data, media_type = export_file(run, name)
    disposition = "inline" if name.endswith(".png") else "attachment"
    return Response(data, media_type=media_type,
                    headers={"Content-Disposition": f'{disposition}; filename="{name}"'})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
