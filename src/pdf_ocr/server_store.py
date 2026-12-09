"""Saved LLM servers for the web UI: name, base URL and API key, kept on this machine.

Keys are stored server-side and never returned to the browser; the UI refers to a
server by id and the web server resolves its URL and key per request.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from pdf_ocr.inference import DEFAULT_API_BASE

ENV_ID = "env"  # the endpoint configured through .env / environment variables


def store_path() -> Path:
    if override := os.getenv("OCR_SERVERS_FILE"):
        return Path(override)
    base = os.getenv("XDG_CONFIG_HOME") or os.getenv("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "local-llm-pdf-ocr" / "servers.json"


def _load() -> list[dict]:
    try:
        data = json.loads(store_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return [s for s in data.get("servers", []) if isinstance(s, dict) and s.get("id")]


def _save(servers: list[dict]) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"servers": servers}, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)  # no-op beyond read-only on Windows; the file lives in the user's profile
    except OSError:
        pass
    os.replace(tmp, path)


def _validate(name: str, api_base: str) -> tuple[str, str]:
    name, api_base = name.strip(), api_base.strip().rstrip("/")
    if not name or len(name) > 80:
        raise ValueError("Name must be 1-80 characters")
    url = urlsplit(api_base)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("Base URL must be an http:// or https:// URL")
    return name, api_base


def _public(server: dict) -> dict:
    key = server.get("api_key") or ""
    return {
        "id": server["id"], "name": server["name"], "api_base": server["api_base"],
        "has_key": bool(key), "key_hint": f"…{key[-4:]}" if len(key) >= 8 else "",
        "editable": server["id"] != ENV_ID,
    }


def _env_server() -> dict:
    return {"id": ENV_ID, "name": "Default (.env)",
            "api_base": os.getenv("LLM_API_BASE", DEFAULT_API_BASE), "api_key": os.getenv("LLM_API_KEY", "")}


def list_public() -> list[dict]:
    return [_public(s) for s in [_env_server(), *_load()]]


def resolve(server_id: str) -> tuple[str, str | None]:
    """(api_base, api_key) for a saved server; api_key None means "use the environment key"."""
    if server_id == ENV_ID:
        return _env_server()["api_base"], None
    for server in _load():
        if server["id"] == server_id:
            return server["api_base"], server.get("api_key") or ""
    raise KeyError(server_id)


def create(name: str, api_base: str, api_key: str) -> dict:
    name, api_base = _validate(name, api_base)
    server = {"id": uuid.uuid4().hex[:12], "name": name, "api_base": api_base, "api_key": api_key.strip()}
    _save([*_load(), server])
    return _public(server)


def update(server_id: str, name: str, api_base: str, api_key: str | None) -> dict:
    """`api_key` None keeps the saved key, unless the URL changed: a kept key never follows a new host."""
    name, api_base = _validate(name, api_base)
    servers = _load()
    for server in servers:
        if server["id"] == server_id:
            if api_key is not None:
                server["api_key"] = api_key.strip()
            elif server["api_base"] != api_base:
                server["api_key"] = ""
            server.update(name=name, api_base=api_base)
            _save(servers)
            return _public(server)
    raise KeyError(server_id)


def delete(server_id: str) -> None:
    servers = _load()
    kept = [s for s in servers if s["id"] != server_id]
    if len(kept) == len(servers):
        raise KeyError(server_id)
    _save(kept)
