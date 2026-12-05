"""API FastAPI : Secure GPU Upscaler."""
import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.engine import UpscaleEngine
from app.metrics import compute_ssim
from app.security import MAX_FILE_SIZE, validate_image_upload
from app.telemetry import TelemetryRegistry

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = os.getenv("MODEL_PATH", str(ROOT / "weights" / "RealESRGAN_x4plus_anime_6B.pth"))
TILE_SIZE = 512
MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "4")))
ADMISSION_TIMEOUT_S = max(0.0, float(os.getenv("ADMISSION_TIMEOUT_S", "0.25")))
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(raw_value: str | None) -> str:
    """Valide l'identifiant de requête client ou génère un identifiant sûr."""
    if raw_value and _REQUEST_ID_RE.fullmatch(raw_value):
        return raw_value
    return uuid.uuid4().hex[:12]

_EXTRA_FIELDS = (
    "event",
    "request_id",
    "input_shape",
    "inference_ms",
    "vram_peak_mb",
    "ssim",
)


class JsonFormatter(logging.Formatter):
    """Sérialise les logs applicatifs en JSON structuré (une ligne par événement)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        return json.dumps(payload, ensure_ascii=False)


def _get_logger() -> logging.Logger:
    log = logging.getLogger("upscaler")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


logger = _get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement unique du modèle en VRAM
    app.state.engine = UpscaleEngine(MODEL_PATH, device="cuda", half=True)
    app.state.gpu_lock = threading.Lock()  # une seule inférence GPU à la fois
    app.state.admission_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    app.state.telemetry = TelemetryRegistry()
    logger.info("Modèle chargé en VRAM", extra={"event": "model_loaded"})
    yield
    del app.state.engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Secure GPU Upscaler API", lifespan=lifespan)


def _run_inference(engine: UpscaleEngine, lock: threading.Lock, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with lock:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result_rgb = engine.upscale_image(rgb, tile_size=TILE_SIZE)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    ssim = compute_ssim(rgb, result_rgb)
    return result_rgb, elapsed_ms, peak_mb, ssim


@app.post("/api/v1/upscale")
async def upscale(request: Request, file: UploadFile = File(...)):
    req_id = _resolve_request_id(request.headers.get("X-Request-ID"))
    telemetry: TelemetryRegistry = request.app.state.telemetry
    sem: asyncio.Semaphore = request.app.state.admission_sem

    try:
        await asyncio.wait_for(sem.acquire(), timeout=ADMISSION_TIMEOUT_S)
    except asyncio.TimeoutError:
        telemetry.record_overload_rejection()
        logger.warning(
            "Requete rejetee : file d'admission GPU saturee",
            extra={"event": "admission_rejected", "request_id": req_id},
        )
        raise HTTPException(status_code=503, detail="Serveur saturé, réessayer plus tard.")

    try:
        # Lecture bornée : jamais plus de MAX_FILE_SIZE + 1 octets en mémoire
        data = await file.read(MAX_FILE_SIZE + 1)
        try:
            bgr = validate_image_upload(data)
        except HTTPException as exc:
            telemetry.record_status(exc.status_code)
            raise

        engine = request.app.state.engine
        try:
            result_rgb, elapsed_ms, peak_mb, ssim = await run_in_threadpool(
                _run_inference, engine, request.app.state.gpu_lock, bgr
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            telemetry.record_oom()
            logger.error("Dépassement mémoire VRAM lors de l'inférence", extra={"event": "gpu_oom", "request_id": req_id})
            raise HTTPException(status_code=503, detail="VRAM insuffisante, réessayer plus tard.")

        ok, png = cv2.imencode(".png", cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            telemetry.record_status(500)
            raise HTTPException(status_code=500, detail="Échec de l'encodage de la sortie.")

        telemetry.record_inference(elapsed_ms, peak_mb, ssim)

        logger.info(
            "Inférence terminée",
            extra={
                "event": "upscale_completed",
                "request_id": req_id,
                "input_shape": f"{bgr.shape[1]}x{bgr.shape[0]}",
                "inference_ms": round(elapsed_ms, 1),
                "vram_peak_mb": round(peak_mb, 1),
                "ssim": ssim,
            },
        )

        return Response(
            content=png.tobytes(),
            media_type="image/png",
            headers={
                "X-Request-ID": req_id,
                "X-Inference-Time-Ms": f"{elapsed_ms:.1f}",
                "X-VRAM-Usage-MB": f"{peak_mb:.1f}",
                "X-SSIM-Score": f"{ssim:.2f}",
            },
        )
    finally:
        sem.release()


@app.get("/api/v1/health")
async def health():
    if not torch.cuda.is_available():
        return {"status": "degraded", "gpu_name": None, "vram_free_mb": 0.0}
    free_bytes, _total = torch.cuda.mem_get_info()
    return {
        "status": "ok",
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_free_mb": round(free_bytes / (1024 ** 2), 1),
    }


@app.get("/metrics")
async def prometheus_metrics(request: Request):
    telemetry: TelemetryRegistry = request.app.state.telemetry
    return Response(
        content=telemetry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )

