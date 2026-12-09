"""
FastAPI web server: thin wrapper around OCRPipeline with WebSocket progress.

The browser exposes the full CLI option surface (engine, model, endpoint,
and the per-path tuning knobs). This module is the trust boundary: every
bound the UI presents is *re-validated* here, because a direct caller
(curl + a client_id) never runs the frontend's checks.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from fastapi import Body, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from pdf_ocr import (
    HybridAligner,
    OCRPipeline,
    OCRProcessor,
    PDFHandler,
    PromptedGroundedOCR,
    SUPPORTED_FORMATS,
    media_type_for,
    resolve_output_writer,
    suffix_for_format,
)
from pdf_ocr.core.pdf import IMAGE_EXTENSIONS
from pdf_ocr import server_store
from pdf_ocr.inference import DEFAULT_API_BASE

# Resolve the bundled static directory relative to this module so the server
# works regardless of the user's CWD when launched via the installed
# `local-llm-pdf-ocr-server` entry point.
_STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI()
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.middleware("http")
async def _revalidate_ui(request: Request, call_next):
    # The page and its script/styles change together; revalidating stops a new page running old code.
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# High-level progress shape sent to the browser. We translate the pipeline's
# fine-grained (stage, current, total) tuples into a single 0-100 percent.
# Grounded and text-only paths only emit a subset of these stages; the
# unmentioned ones are simply skipped, which is fine — the bar advances
# through whichever stages actually fire.
_STAGE_WEIGHTS = {
    "convert": (0, 15),    # 0-15% => PDF rasterization
    "detect": (15, 25),    # 15-25% => Surya batch detection
    "ocr": (25, 75),       # 25-75% => per-page LLM OCR + DP alignment
    "refine": (75, 90),    # 75-90% => per-box crop re-OCR (if any)
    "embed": (90, 100),    # 90-100% => PDF assembly
}


def stage_to_percent(stage: str, current: int, total: int) -> int:
    lo, hi = _STAGE_WEIGHTS.get(stage, (0, 100))
    if total <= 0:
        return lo
    return lo + int((current / total) * (hi - lo))


# --- option parsing / validation -------------------------------------------

_ENGINES = ("hybrid", "grounded", "text")
_DENSE_MODES = ("auto", "always", "never")
_PREPROCESS_MODES = ("auto", "always", "never")
_HTML_MODES = ("scaled", "letter-spacing", "full-height")
_INPUT_SUFFIXES = frozenset({".pdf"}) | IMAGE_EXTENSIONS
# Job ids name temp files, so they must not carry path separators or dots.
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")

logger = logging.getLogger(__name__)


def _text_path(job_id: str) -> str | None:
    """Temp path of a job's extracted text, or None for an unsafe id."""
    if not _JOB_ID.fullmatch(job_id):
        return None
    return os.path.join(tempfile.gettempdir(), f"text_{job_id}.json")


def _loggable_endpoint(base: str) -> str:
    """`base` without user info, query or fragment, which can carry secrets."""
    try:
        url = urlsplit(base)
    except ValueError:
        return "<invalid endpoint>"
    return urlunsplit((url.scheme, url.netloc.rpartition("@")[2], url.path, "", ""))


class _OptionError(ValueError):
    """A client-supplied option is out of range → surfaced as HTTP 400."""


def _clamp_int(value: int, lo: int, hi: int, default: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _parse_limit(raw: str, name: str, cast, hi):
    """`""` → None (built-in default); otherwise a positive number capped at `hi`."""
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        v = cast(raw)
    except ValueError:
        raise _OptionError(f"{name} must be a positive {cast.__name__}; got {raw!r}")
    if not v > 0:  # also rejects NaN, which compares false
        raise _OptionError(f"{name} must be greater than 0; got {raw!r}")
    return min(hi, v)


def _parse_min_confidence(raw: str):
    """`""` → None (keep all boxes); otherwise a float clamped to 0..1."""
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        raise _OptionError(
            f"min_box_confidence must be a number in 0..1; got {raw!r}"
        )
    return max(0.0, min(1.0, v))


class ConnectionManager:
    def __init__(self):
        self.active: dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active[client_id] = websocket

    def disconnect(self, client_id: str):
        self.active.pop(client_id, None)

    async def send_progress(
        self, client_id: str, message: str, percent: int, stage: str | None = None,
    ):
        ws = self.active.get(client_id)
        if ws is None:
            return
        payload = {"status": message, "percent": percent}
        if stage:
            payload["stage"] = stage
        try:
            await ws.send_json(payload)
        except Exception:
            self.disconnect(client_id)


manager = ConnectionManager()

# Process-wide Surya aligner. Constructing HybridAligner loads the
# detection model (seconds of latency plus GPU/CPU memory), and the
# predictor is reusable across requests — paying that cost per upload
# serializes users behind redundant model loads. Built lazily off the
# event loop on first use; the lock keeps a burst of first requests
# from loading the model multiple times. Model/endpoint choices never
# touch this — they only construct the per-request LLM backend.
_aligner_lock = asyncio.Lock()
_shared_aligner = None


async def _get_aligner():
    global _shared_aligner
    if _shared_aligner is None:
        async with _aligner_lock:
            if _shared_aligner is None:
                _shared_aligner = await asyncio.to_thread(HybridAligner)
    return _shared_aligner


@app.get("/")
async def read_index():
    return FileResponse(_STATIC_DIR / "index.html")


def _api_key_for_endpoint(api_base: str | None, supplied: str = "") -> str | None:
    """Prefer a key the user typed; never forward the server-side secret to another endpoint."""
    if supplied.strip():
        return supplied.strip()
    configured = os.getenv("LLM_API_BASE", DEFAULT_API_BASE).strip().rstrip("/")
    if api_base and api_base.strip().rstrip("/") != configured:
        return ""
    return None  # use LLM_API_KEY for the configured endpoint


def _server_endpoint(server: str) -> tuple[str, str | None]:
    try:
        return server_store.resolve(server)
    except KeyError:
        raise HTTPException(404, "Unknown server")


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _require_trusted_host(request: Request) -> None:
    """Server management only for this machine's own names, and only same-origin.

    Checking Host defeats DNS rebinding, where a hostile site's name resolves to
    127.0.0.1; checking Origin keeps other sites from posting even when Host matches.
    Extra names (a LAN address the server is bound to) come from OCR_ALLOWED_HOSTS.
    """
    allowed = _LOOPBACK_HOSTS | {h.strip().lower() for h in os.getenv("OCR_ALLOWED_HOSTS", "").split(",") if h.strip()}
    host = request.headers.get("host", "")
    if (urlsplit(f"//{host}").hostname or "") not in allowed:
        raise HTTPException(403, "Server management is only available from this machine's own address")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc.lower() != host.lower():
        raise HTTPException(403, "Cross-origin server management is not allowed")


@app.get("/servers")
async def list_servers():
    """Saved servers without their keys; the configured .env endpoint comes first."""
    return {"servers": server_store.list_public()}


@app.post("/servers")
async def create_server(request: Request, name: str = Body(...), api_base: str = Body(...), api_key: str = Body("")):
    _require_trusted_host(request)
    try:
        return server_store.create(name, api_base, api_key)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.put("/servers/{server_id}")
async def update_server(request: Request, server_id: str, name: str = Body(...), api_base: str = Body(...),
                        api_key: str | None = Body(None)):
    """A null key keeps the saved one, unless the base URL changed."""
    _require_trusted_host(request)
    try:
        return server_store.update(server_id, name, api_base, api_key)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except KeyError:
        raise HTTPException(404, "Unknown server")


@app.delete("/servers/{server_id}")
async def delete_server(request: Request, server_id: str):
    _require_trusted_host(request)
    try:
        server_store.delete(server_id)
    except KeyError:
        raise HTTPException(404, "Unknown server")
    return {"ok": True}


@app.get("/models")
async def list_models(api_base: str = "", server: str = "", x_llm_api_key: str = Header("")):
    """Model IDs advertised by the configured (or supplied) LLM endpoint.

    Powers the web UI's model picker. **Fails soft**: when the endpoint
    is unreachable or doesn't implement `/v1/models`, returns an empty
    list plus the error string, so the UI can still let the user type a
    model name by hand and see which endpoint it's pointed at. `api_base`
    defaults to `LLM_API_BASE` from the environment, then the built-in endpoint.
    """
    from pdf_ocr.inference import LLMConfig, OpenAICompatibleClient

    if server:
        base, saved_key = _server_endpoint(server)
        key = x_llm_api_key.strip() or saved_key
    else:
        base = api_base.strip() or os.getenv("LLM_API_BASE", DEFAULT_API_BASE)
        key = _api_key_for_endpoint(base, x_llm_api_key)
    # The .env model belongs to the .env endpoint; a saved server has no default.
    default_model = os.getenv("LLM_MODEL", "") if server in ("", server_store.ENV_ID) else ""
    try:
        config = LLMConfig.from_env(
            api_base=base, api_key=key, require_model=False,
        )
        async with OpenAICompatibleClient(config) as client:
            models = await client.list_models()
        return {"endpoint": config.api_base, "default": default_model, "models": models}
    except Exception as exc:
        # Exception text and tracebacks can echo caller-supplied credentials; log the type only.
        logger.warning("model listing failed for %s: %s", _loggable_endpoint(base), type(exc).__name__)
        return {"endpoint": base, "default": default_model, "models": [],
                "error": "Could not list models from this endpoint"}


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            await websocket.receive_text()  # keepalive
    except WebSocketDisconnect:
        manager.disconnect(client_id)


@app.post("/process")
async def process_pdf(
    file: UploadFile = File(...),
    client_id: str = Form(...),
    engine: str = Form("hybrid"),
    format: str = Form("pdf"),
    model: str = Form(""),
    model_profile: str = Form(""),
    api_base: str = Form(""),
    api_key: str = Form(""),
    server: str = Form(""),
    dpi: int = Form(200),
    pages: str = Form(""),
    concurrency: int = Form(0),
    max_image_dim: str = Form(""),
    refine: bool = Form(True),
    dense_mode: str = Form("auto"),
    dense_threshold: int = Form(60),
    preprocess: str = Form("auto"),
    min_box_confidence: str = Form(""),
    html_mode: str = Form("scaled"),
    html_invert_dark: bool = Form(False),
    html_hover_text: bool = Form(False),
    verify_model: bool = Form(True),
    text_only: bool = Form(False),
    page_timeout: str = Form(""),
    page_max_tokens: str = Form(""),
    crop_timeout: str = Form(""),
    crop_max_tokens: str = Form(""),
):
    """OCR an uploaded file with the full CLI option surface.

    `engine` selects the pipeline path:
      * `hybrid`   — Surya layout + full-page LLM + DP alignment + refine
      * `grounded` — a bbox-native VLM returns text + coordinates in one call
      * `text`     — fast full-page plain-text dump (no Surya, no alignment)

    `text_only=true` is accepted as a synonym for `engine=text` (keeps the
    older frontend working). `model` / `api_base` override the `.env`
    defaults per request; empty strings fall back to the environment.

    Every enum and numeric bound is validated here rather than trusted
    from the client — a direct caller bypasses the browser entirely.
    """
    text_path = _text_path(client_id)
    if text_path is None:
        return JSONResponse(status_code=400, content={"error": "invalid client_id"})

    # --- normalize engine (text_only is the legacy synonym) ---
    if text_only:
        engine = "text"
    if engine not in _ENGINES:
        return JSONResponse(
            status_code=400,
            content={"error": f"unknown engine {engine!r}; expected one of {_ENGINES}"},
        )
    is_text = engine == "text"
    is_grounded = engine == "grounded"

    # --- validate output format + enum knobs ---
    if is_text:
        format = "txt"  # text-only always dumps plain text
    if format not in SUPPORTED_FORMATS:
        return JSONResponse(
            status_code=400,
            content={"error": f"unsupported format {format!r}; "
                              f"expected one of {SUPPORTED_FORMATS}"},
        )
    if dense_mode not in _DENSE_MODES:
        return JSONResponse(status_code=400, content={"error": f"invalid dense_mode {dense_mode!r}"})
    if preprocess not in _PREPROCESS_MODES:
        return JSONResponse(status_code=400, content={"error": f"invalid preprocess {preprocess!r}"})
    if html_mode not in _HTML_MODES:
        return JSONResponse(status_code=400, content={"error": f"invalid html_mode {html_mode!r}"})
    model_profile = model_profile.strip()
    if model_profile:
        from pdf_ocr.core.profiles import resolve_profile

        try:
            resolve_profile(model, model_profile)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
    try:
        min_conf = _parse_min_confidence(min_box_confidence)
        page_timeout_arg = _parse_limit(page_timeout, "page_timeout", float, 3600.0)
        page_max_tokens_arg = _parse_limit(page_max_tokens, "page_max_tokens", int, 65536)
        crop_timeout_arg = _parse_limit(crop_timeout, "crop_timeout", float, 3600.0)
        crop_max_tokens_arg = _parse_limit(crop_max_tokens, "crop_max_tokens", int, 8192)
    except _OptionError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    # --- clamp numeric bounds server-side (frontend limits are courtesy only) ---
    dpi = _clamp_int(dpi, 72, 600, 200)
    # Blank = auto: the model profile's size, capped by the advertised context window.
    max_image_dim = _clamp_int(max_image_dim, 256, 4096, 2048) if max_image_dim.strip() else None
    dense_threshold = _clamp_int(dense_threshold, 1, 100000, 60)
    if concurrency and concurrency > 0:
        concurrency = max(1, min(16, concurrency))
    else:
        concurrency = max(1, min(16, int(os.getenv("OCR_CONCURRENCY", 2))))

    model_arg = model.strip() or None
    if server:
        api_base_arg, api_key_arg = _server_endpoint(server)
    else:
        api_base_arg = api_base.strip() or None
        api_key_arg = _api_key_for_endpoint(api_base_arg, api_key)
    pages_arg = pages.strip() or None

    output_suffix = suffix_for_format(format)

    # Preserve the real input extension so PDFHandler routes images to its
    # image path instead of trying to parse them as a PDF (issue: images
    # were previously saved with a hardcoded `.pdf` suffix and misrouted).
    in_suffix = Path(file.filename or "").suffix.lower()
    if in_suffix not in _INPUT_SUFFIXES:
        in_suffix = ".pdf"

    with tempfile.NamedTemporaryFile(delete=False, suffix=in_suffix) as tmp_input:
        shutil.copyfileobj(file.file, tmp_input)
        input_path = tmp_input.name
    output_path = os.path.join(
        tempfile.gettempdir(), f"output_{uuid.uuid4()}{output_suffix}",
    )

    # HTML in the web path must be a single self-contained file — the
    # FileResponse can't ship sidecar JPEGs to the browser — so page
    # images are always inlined. The other HTML knobs are honored.
    output_writer = resolve_output_writer(
        output_path,
        html_mode=html_mode,
        html_inline_images=True,
        html_invert_dark=html_invert_dark,
        html_hover_text=html_hover_text,
    )

    backend = None
    try:
        await manager.send_progress(client_id, "Initializing...", 5)

        if is_grounded:
            backend = PromptedGroundedOCR(
                api_base=api_base_arg, model=model_arg, max_image_dim=max_image_dim,
                dpi=dpi, concurrency=concurrency, api_key=api_key_arg,
                **({"profile": model_profile} if model_profile else {}),
                **({"timeout_s": page_timeout_arg} if page_timeout_arg else {}),
                **({"max_tokens": page_max_tokens_arg} if page_max_tokens_arg else {}),
            )
        else:
            backend = OCRProcessor(api_base=api_base_arg, model=model_arg, api_key=api_key_arg,
                                   page_timeout_s=page_timeout_arg, page_max_tokens=page_max_tokens_arg,
                                   crop_timeout_s=crop_timeout_arg, crop_max_tokens=crop_max_tokens_arg,
                                   **({"profile": model_profile} if model_profile else {}))

        # Fail fast on model mismatch (issue #7). The client can opt out per
        # request; OCR_VERIFY_MODEL=0 forces it off server-wide (for servers
        # that don't expose /v1/models).
        if verify_model and os.getenv("OCR_VERIFY_MODEL", "1") != "0":
            await backend.ensure_model_available()
        max_image_dim = await backend.fit_image_dim(max_image_dim)

        pipeline = OCRPipeline(
            aligner=await _get_aligner() if not (is_text or is_grounded) else None,
            ocr_processor=None if is_grounded else backend,
            grounded_backend=backend if is_grounded else None,
            pdf_handler=PDFHandler(),
            output_writer=output_writer,
        )

        async def on_progress(stage, current, total, message):
            await manager.send_progress(
                client_id, message, stage_to_percent(stage, current, total), stage=stage,
            )

        pages_text = await pipeline.run(
            input_path, output_path,
            dpi=dpi,
            pages=pages_arg,
            concurrency=concurrency,
            refine=refine,
            max_image_dim=max_image_dim,
            dense_threshold=dense_threshold,
            dense_mode=dense_mode,
            preprocess=preprocess,
            min_box_confidence=min_conf,
            text_only=is_text,
            progress=on_progress,
        )

        # Save per-page raw LLM text so the UI's "View Text" preview can fetch it.
        with open(text_path, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in pages_text.items()}, f)

        await manager.send_progress(client_id, "Done! Preparing download...", 100)
        # Strip the original extension from `file.filename` so the download
        # is named with the chosen format's suffix instead of ending up like
        # `ocr_scan.pdf.html`.
        base_name = Path(file.filename or "ocr_output").stem
        return FileResponse(
            output_path,
            media_type=media_type_for(output_path),
            filename=f"ocr_{base_name}{output_suffix}",
            background=BackgroundTask(_cleanup, input_path),
        )
    except Exception as e:
        await manager.send_progress(client_id, f"Error: {e}", 0)
        _cleanup(input_path)
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if backend is not None:
            await backend.aclose()


@app.get("/text/{job_id}")
async def get_text(job_id: str):
    text_path = _text_path(job_id)
    if text_path and os.path.exists(text_path):
        return FileResponse(text_path, media_type="application/json")
    return JSONResponse(status_code=404, content={"error": "Text not found"})


def _cleanup(*paths):
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


def _open_browser_when_ready(url: str, host: str, port: int, timeout_s: float = 60.0) -> None:
    """Open the dashboard once the server accepts connections, without blocking startup."""
    import socket
    import threading
    import time
    import webbrowser

    def wait_then_open():
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, port), timeout=1):
                    webbrowser.open(url)
                    return
            except OSError:
                time.sleep(0.3)

    threading.Thread(target=wait_then_open, daemon=True).start()


def main(argv: list[str] | None = None, prog: str | None = None, open_browser: bool = False) -> None:
    """Start the web dashboard: `local-llm-pdf-ocr serve`, or the `local-llm-pdf-ocr-server` script."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Start the Local LLM PDF OCR web dashboard.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=open_browser,
                        help="Open the dashboard in a browser once it is ready")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (development)")
    args = parser.parse_args(argv)
    if args.host not in _LOOPBACK_HOSTS | {"0.0.0.0", "::"}:
        # A specific bind address is this machine's own name for server management.
        os.environ["OCR_ALLOWED_HOSTS"] = ",".join(filter(None, [os.getenv("OCR_ALLOWED_HOSTS", ""), args.host]))

    # A wildcard bind is reached through loopback on this machine.
    local_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url_host = f"[{local_host}]" if ":" in local_host else local_host
    url = f"http://{'localhost' if local_host == '127.0.0.1' else url_host}:{args.port}"
    print(f"Dashboard: {url}  (Ctrl+C to stop)", flush=True)
    if args.open:
        _open_browser_when_ready(url, local_host, args.port)

    uvicorn.run(
        "pdf_ocr.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )

if __name__ == "__main__":
    main()
