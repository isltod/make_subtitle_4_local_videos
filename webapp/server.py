"""HTTP layer of the work screen. Listens on this PC only."""
import json
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import PROJECT_ROOT
from webapp import settings
from webapp.jobs import JobManager
from webapp.settings import UserError

APP_ID = "local-subtitle-workbench"
STATIC_DIR = Path(__file__).resolve().parent / "static"

_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class Paths(BaseModel):
    paths: List[str]


class Pick(BaseModel):
    kind: Literal["files", "folder"]


class Start(BaseModel):
    id: Optional[str] = None


class Source(BaseModel):
    use_found: bool


class Key(BaseModel):
    key: str


class Edits(BaseModel):
    version: str
    changes: Dict[int, str]


def create_app(port: int) -> FastAPI:
    manager = JobManager()
    picker_lock = threading.Lock()
    picker: List[subprocess.Popen] = []

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for proc in picker:
            proc.kill()
        manager.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.manager = manager
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def only_our_page(request: Request, call_next):
        """
        Any website open in the browser can send requests to localhost, so only our own page is served:
        the Host check defeats DNS rebinding, and the custom header cannot be sent cross-site
        without a CORS approval that this server never gives.
        """
        host = request.headers.get("host", "")
        cross_site = request.headers.get("sec-fetch-site") in ("cross-site", "same-site")
        api = request.url.path.startswith("/api/")
        origin = request.headers.get("origin")
        if (
            host not in allowed_hosts
            or (api and cross_site)
            or (origin and origin != f"http://{host}")
            or (request.method not in ("GET", "HEAD") and request.headers.get("x-workbench") != "1")
        ):
            return JSONResponse({"detail": "허용되지 않은 요청입니다."}, status_code=403)
        response = await call_next(request)
        response.headers.update(_HEADERS)
        return response

    @app.exception_handler(UserError)
    async def user_error(_: Request, e: UserError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.get("/api/ping")
    def ping():
        return {"app": APP_ID}

    @app.get("/api/info")
    def info():
        return {
            "hardware": settings.hardware(),
            "preset_key": settings.PRESET_KEY,
            "presets": settings.PRESETS,
            "whisper_models": settings.CHOICES["whisper_model"],
            "gemini_models": settings.CHOICES["gemini_model"],
        }

    @app.get("/api/state")
    def state():
        return manager.state()

    # ---------------------------------------------------------------- list
    @app.post("/api/pick")
    def pick(body: Pick):
        if not picker_lock.acquire(blocking=False):
            raise UserError("파일 선택 창이 이미 열려 있어요. 작업 표시줄을 확인해 주세요.")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "webapp.picker", body.kind],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            picker.append(proc)
            out, _ = proc.communicate()
            picker.remove(proc)
        finally:
            picker_lock.release()
        if proc.returncode != 0:
            raise UserError("파일 선택 창을 열지 못했어요. 경로를 직접 붙여 넣어 주세요.")
        paths = json.loads(out)
        return add(Paths(paths=paths)) if paths else {"found": 0, "added": 0, "already_done": 0, "cancelled": True}

    @app.post("/api/jobs")
    def add(body: Paths):
        return manager.add(body.paths, recursive=settings.load()["include_subfolders"])

    @app.delete("/api/jobs/{job_id}")
    def remove(job_id: str):
        manager.remove(job_id)

    @app.post("/api/jobs/clear-done")
    def clear_done():
        manager.clear_done()

    @app.put("/api/jobs/{job_id}/source")
    def set_source(job_id: str, body: Source):
        manager.set_source(job_id, body.use_found)

    @app.post("/api/jobs/{job_id}/reveal")
    def reveal(job_id: str):
        job = manager.get(job_id)
        target = job.output if job.output.exists() else Path(job.path)
        if not target.exists():
            raise UserError("파일을 찾을 수 없어요. 옮기거나 지웠는지 확인해 주세요.")
        if os.name == "nt":
            subprocess.Popen(f'explorer /select,"{target}"')
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(target.parent)])

    # ---------------------------------------------------------------- run
    @app.post("/api/start")
    def start(body: Start):
        manager.start(body.id)

    @app.post("/api/stop")
    def stop():
        manager.stop()

    @app.post("/api/prepare")
    def prepare():
        manager.prepare()

    # ---------------------------------------------------------------- settings
    @app.put("/api/settings")
    def save_settings(body: dict):
        return settings.save(body)

    @app.put("/api/key")
    def save_key(body: Key):
        settings.save_gemini_key(body.key)

    # ---------------------------------------------------------------- subtitle
    @app.get("/api/jobs/{job_id}/subtitle")
    def read_subtitle(job_id: str):
        return manager.read_subtitle(job_id)

    @app.put("/api/jobs/{job_id}/subtitle")
    def write_subtitle(job_id: str, body: Edits):
        return manager.write_subtitle(job_id, body.version, body.changes)

    @app.get("/api/jobs/{job_id}/media")
    def media(job_id: str):
        job = manager.get(job_id)
        if job.is_subtitle or not Path(job.path).exists():
            return JSONResponse({"detail": "영상이 없어요."}, status_code=404)
        return FileResponse(job.path)  # answers Range requests, so seeking works

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True))
    return app
