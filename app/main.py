"""FastAPI server for the simplified MiniMax H3 / 10Eros Max Web-UI on port 8080."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import websockets
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image

from app.comfy_client import ComfyDiscovery, GenerateParams, align_frame_count, compute_dimensions

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
OUTPUTS_DIR = Path(os.environ.get("OUTPUTS_DIR", "/workspace/outputs"))
BOOT_EPOCH_FILE = Path(os.environ.get("BOOT_EPOCH_FILE", "/tmp/pod_start_epoch"))
DOWNLOAD_STATUS_FILE = Path(os.environ.get("DOWNLOAD_STATUS_FILE", "/tmp/download_status.json"))
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

CLIENT_ID = str(uuid.uuid4())
discovery = ComfyDiscovery(COMFY_URL)


class AppState:
    def __init__(self) -> None:
        self.boot_epoch: int = self._load_boot_epoch()
        self.ws_clients: set[WebSocket] = set()
        self.active_job: dict[str, Any] | None = None
        self.jobs: dict[str, dict[str, Any]] = {}  # prompt_id -> meta
        self.bg_tasks: list[asyncio.Task] = []

    @staticmethod
    def _load_boot_epoch() -> int:
        try:
            if BOOT_EPOCH_FILE.is_file():
                return int(BOOT_EPOCH_FILE.read_text(encoding="utf-8").strip())
        except Exception:
            pass
        return int(time.time())

    async def broadcast(self, event: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        msg = json.dumps(event)
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


state = AppState()


def read_download_status() -> dict[str, Any]:
    if not DOWNLOAD_STATUS_FILE.is_file():
        return {"state": "unknown", "percent": 0.0, "message": "Warte auf Download-Status..."}
    try:
        return json.loads(DOWNLOAD_STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "unknown", "percent": 0.0, "message": "Status wird aktualisiert..."}


def _find_saved_video_in_history(history_entry: dict[str, Any]) -> Path | None:
    outputs = history_entry.get("outputs", {})
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("videos", "gifs", "images"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                fname = item.get("filename", "")
                if not fname.lower().endswith((".mp4", ".webm", ".mkv", ".mov")):
                    continue
                subfolder = item.get("subfolder", "")
                ftype = item.get("type", "output")
                base = COMFY_DIR / ("temp" if ftype == "temp" else "output")
                candidate = base / subfolder / fname if subfolder else base / fname
                if candidate.is_file():
                    return candidate
    return None


async def harvest_job(prompt_id: str) -> dict[str, Any] | None:
    job_meta = state.jobs.get(prompt_id)
    if not job_meta:
        return None
    job_id = job_meta["job_id"]
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    target_mp4 = OUTPUTS_DIR / f"{job_id}.mp4"
    target_json = OUTPUTS_DIR / f"{job_id}.json"

    src_video: Path | None = None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{COMFY_URL}/history/{prompt_id}")
            if r.status_code == 200:
                hist = r.json().get(prompt_id, {})
                src_video = _find_saved_video_in_history(hist)
    except Exception:
        pass

    if src_video is None:
        # Fallback: scan ComfyUI output dir for prefix h3_<job_id>
        out_dir = COMFY_DIR / "output"
        if out_dir.is_dir():
            matches = sorted(out_dir.rglob(f"h3_{job_id}*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                src_video = matches[0]

    if src_video and src_video.is_file():
        tmp_mp4 = target_mp4.with_suffix(".mp4.part")
        shutil.copy2(src_video, tmp_mp4)
        os.replace(tmp_mp4, target_mp4)

        job_meta["created_at"] = int(time.time())
        job_meta["elapsed_sec"] = round(time.time() - job_meta.get("started_at", time.time()), 1)
        job_meta["video_file"] = target_mp4.name
        job_meta["size_bytes"] = target_mp4.stat().st_size
        tmp_json = target_json.with_suffix(".json.part")
        tmp_json.write_text(json.dumps(job_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_json, target_json)
        return job_meta
    return None


async def comfy_ws_loop() -> None:
    ws_url = COMFY_URL.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={CLIENT_ID}"
    while True:
        try:
            if not discovery.ready:
                await discovery.refresh()
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                if not discovery.ready:
                    await discovery.refresh()
                await state.broadcast({"type": "comfy_status", "ready": discovery.ready})
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    mtype = msg.get("type")
                    data = msg.get("data", {})
                    if not isinstance(data, dict):
                        continue
                    pid = data.get("prompt_id")

                    if mtype == "progress":
                        val = int(data.get("value", 0))
                        mx = max(1, int(data.get("max", 1)))
                        if state.active_job and (not pid or pid == state.active_job.get("prompt_id")):
                            state.active_job["step"] = val
                            state.active_job["max_steps"] = mx
                        await state.broadcast({"type": "progress", "value": val, "max": mx, "prompt_id": pid})

                    elif mtype == "executing":
                        node = data.get("node")
                        if node is None and pid:
                            # Execution finished for prompt_id
                            meta = await harvest_job(pid)
                            if state.active_job and state.active_job.get("prompt_id") == pid:
                                state.active_job = None
                            if meta:
                                await state.broadcast({"type": "completed", "job": meta})
                            else:
                                await state.broadcast({"type": "error", "message": "Video-Datei wurde nach Abschluss nicht gefunden.", "prompt_id": pid})
                        else:
                            await state.broadcast({"type": "executing", "node": node, "prompt_id": pid})

                    elif mtype == "execution_error":
                        if state.active_job and state.active_job.get("prompt_id") == pid:
                            state.active_job = None
                        err_msg = data.get("exception_message") or "ComfyUI Ausführungsfehler"
                        await state.broadcast({"type": "error", "message": err_msg, "prompt_id": pid})

                    elif mtype == "execution_interrupted":
                        if state.active_job and state.active_job.get("prompt_id") == pid:
                            state.active_job = None
                        await state.broadcast({"type": "interrupted", "prompt_id": pid})
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(2.0)


async def discovery_loop() -> None:
    while True:
        try:
            if not discovery.ready:
                ok = await discovery.refresh()
                if ok:
                    await state.broadcast({"type": "comfy_status", "ready": True, "options": discovery.options()})
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(3.0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    state.bg_tasks = [
        asyncio.create_task(comfy_ws_loop()),
        asyncio.create_task(discovery_loop()),
    ]
    yield
    for t in state.bg_tasks:
        t.cancel()


app = FastAPI(title="10Eros Max H3 Simple UI", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if not STATIC_INDEX.is_file():
        return HTMLResponse("<h1>UI nicht gefunden</h1>", status_code=500)
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> JSONResponse:
    dl = read_download_status()
    if not discovery.ready and dl.get("state") in ("done", "unknown"):
        await discovery.refresh()
    return JSONResponse(
        {
            "boot_epoch": state.boot_epoch,
            "uptime_seconds": max(0, int(time.time()) - state.boot_epoch),
            "download": dl,
            "comfy": {
                "ready": discovery.ready,
                "error": discovery.error,
                **discovery.options(),
            },
            "active_job": state.active_job,
        }
    )


@app.post("/api/preview-dimensions")
async def preview_dimensions(
    aspect: str = Form("auto"),
    resolution: str = Form("480p"),
    mode: str = Form("draft"),
    duration_sec: float = Form(5.0),
    image_width: int = Form(0),
    image_height: int = Form(0),
) -> JSONResponse:
    img_sz = (image_width, image_height) if image_width > 0 and image_height > 0 else None
    w, h = compute_dimensions(aspect, resolution, mode, img_sz)
    frames = align_frame_count(duration_sec)
    return JSONResponse({"width": w, "height": h, "frames": frames})


async def _upload_image_to_comfy(upload: UploadFile, prefix: str) -> tuple[str, tuple[int, int]]:
    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f"Leere Bilddatei für {prefix}.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            img_size = im.size
            fmt = (im.format or "PNG").lower()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ungültiges Bild ({prefix}): {exc}") from exc

    ext = "jpg" if fmt in ("jpeg", "jpg") else ("webp" if fmt == "webp" else "png")
    fname = f"{prefix}_{uuid.uuid4().hex[:8]}.{ext}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        files = {"image": (fname, raw, upload.content_type or f"image/{ext}")}
        data = {"overwrite": "true"}
        resp = await client.post(f"{COMFY_URL}/upload/image", files=files, data=data)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"ComfyUI Image-Upload fehlgeschlagen: {resp.text}")
        res_json = resp.json()
        return res_json.get("name", fname), img_size


@app.post("/api/generate")
async def generate(
    prompt: str = Form(""),
    audio_prompt: str = Form(""),
    negative_prompt: str = Form(""),
    model: str = Form(""),
    mode: str = Form("draft"),
    duration_sec: float = Form(5.0),
    aspect: str = Form("auto"),
    resolution: str = Form("480p"),
    steps: int = Form(8),
    cfg: float = Form(1.0),
    sampler: str = Form("euler"),
    scheduler: str = Form("simple"),
    seed: int = Form(-1),
    first_frame: UploadFile | None = File(None),
    last_frame: UploadFile | None = File(None),
) -> JSONResponse:
    if not discovery.ready:
        ok = await discovery.refresh()
        if not ok:
            raise HTTPException(status_code=503, detail="ComfyUI ist noch nicht bereit. Bitte kurz warten.")

    if state.active_job is not None:
        raise HTTPException(status_code=409, detail="Es läuft bereits eine Generierung.")

    first_name: str | None = None
    first_size: tuple[int, int] | None = None
    last_name: str | None = None

    if first_frame is not None and first_frame.filename:
        first_name, first_size = await _upload_image_to_comfy(first_frame, "first")
    if last_frame is not None and last_frame.filename:
        last_name, _ = await _upload_image_to_comfy(last_frame, "last")

    job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    params = GenerateParams(
        prompt=prompt,
        audio_prompt=audio_prompt,
        negative_prompt=negative_prompt,
        first_frame_name=first_name,
        last_frame_name=last_name,
        first_frame_size=first_size,
        model=model or discovery.options()["default_model"],
        mode="final" if mode == "final" else "draft",
        duration_sec=max(3.0, min(15.0, float(duration_sec))),
        aspect=aspect,
        resolution="720p" if resolution == "720p" else "480p",
        steps=steps,
        cfg=cfg,
        sampler=sampler,
        scheduler=scheduler,
        seed=seed,
    )

    try:
        workflow, meta = discovery.build_workflow(params, job_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            f"{COMFY_URL}/prompt",
            json={"prompt": workflow, "client_id": CLIENT_ID},
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"ComfyUI Prompt-Fehler: {resp.text}")
        res_data = resp.json()

    prompt_id = res_data["prompt_id"]
    meta["prompt_id"] = prompt_id
    meta["started_at"] = time.time()
    state.jobs[prompt_id] = meta
    state.active_job = {
        "job_id": job_id,
        "prompt_id": prompt_id,
        "step": 0,
        "max_steps": meta["steps"],
        "started_at": meta["started_at"],
    }
    await state.broadcast({"type": "started", "job": meta})
    return JSONResponse({"job_id": job_id, "prompt_id": prompt_id, "meta": meta})


@app.post("/api/interrupt")
async def interrupt_generation() -> JSONResponse:
    async with httpx.AsyncClient(timeout=10.0) as client:
        await client.post(f"{COMFY_URL}/interrupt")
    state.active_job = None
    return JSONResponse({"ok": True})


@app.get("/api/outputs")
async def list_outputs() -> JSONResponse:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for mp4 in sorted(OUTPUTS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        job_id = mp4.stem
        meta_path = OUTPUTS_DIR / f"{job_id}.json"
        meta: dict[str, Any] = {"job_id": job_id, "video_file": mp4.name, "size_bytes": mp4.stat().st_size}
        if meta_path.is_file():
            try:
                meta.update(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        meta["created_at"] = meta.get("created_at") or int(mp4.stat().st_mtime)
        items.append(meta)
    return JSONResponse({"items": items})


@app.get("/api/outputs/zip")
async def download_all_zip() -> StreamingResponse:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [p for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".json")]
    )
    if not files:
        raise HTTPException(status_code=404, detail="Keine Videos zum Herunterladen vorhanden.")

    # Stream directly from temp file on disk to avoid RAM spikes for many MP4s
    tmp_zip = OUTPUTS_DIR / ".bundle_tmp.zip"
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            zf.write(p, arcname=p.name)

    def file_stream():
        try:
            with open(tmp_zip, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    yield chunk
        finally:
            try:
                tmp_zip.unlink(missing_ok=True)
            except OSError:
                pass

    stamp = time.strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        file_stream(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="10eros_outputs_{stamp}.zip"'},
    )


@app.get("/api/outputs/{job_id}/video")
async def get_output_video(job_id: str) -> FileResponse:
    safe_id = Path(job_id).name
    mp4 = OUTPUTS_DIR / f"{safe_id}.mp4"
    if not mp4.is_file():
        raise HTTPException(status_code=404, detail="Video nicht gefunden.")
    return FileResponse(mp4, media_type="video/mp4", filename=mp4.name)


@app.get("/api/outputs/{job_id}/meta")
async def get_output_meta(job_id: str) -> JSONResponse:
    safe_id = Path(job_id).name
    meta_path = OUTPUTS_DIR / f"{safe_id}.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="Metadaten nicht gefunden.")
    return JSONResponse(json.loads(meta_path.read_text(encoding="utf-8")))


@app.delete("/api/outputs/{job_id}")
async def delete_output(job_id: str) -> JSONResponse:
    safe_id = Path(job_id).name
    deleted = False
    for ext in (".mp4", ".json"):
        p = OUTPUTS_DIR / f"{safe_id}{ext}"
        if p.is_file():
            p.unlink()
            deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail="Clip nicht gefunden.")
    return JSONResponse({"ok": True})


@app.websocket("/api/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    state.ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.ws_clients.discard(ws)
    except Exception:
        state.ws_clients.discard(ws)
