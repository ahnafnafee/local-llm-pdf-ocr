"""
Tests for the FastAPI server's format dispatch and HTTP surface.

The full pipeline is stubbed to avoid loading Surya / hitting an LLM —
we patch `OCRPipeline` so `/process` returns a tiny synthetic output
file in the requested format. That's enough to verify:

  * the `format` form field is accepted and validated
  * the response Content-Type / Content-Disposition track the format
  * unsupported formats return HTTP 400
  * the default format (no `format` field) is still PDF

A small smoke test also exercises the `/` and `/text/{job_id}` endpoints
to keep regressions visible.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest


_HAS_FASTAPI = True
try:
    from fastapi.testclient import TestClient  # noqa: F401
except ImportError:  # pragma: no cover - optional dep
    _HAS_FASTAPI = False

pytestmark = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi extras not installed (uv sync --extra web)",
)


@pytest.fixture
def skip_model_verification(monkeypatch):
    from unittest.mock import AsyncMock
    from pdf_ocr.core.ocr import OCRProcessor
    from pdf_ocr.core.grounded import PromptedGroundedOCR

    monkeypatch.setattr(OCRProcessor, "ensure_model_available", AsyncMock())
    monkeypatch.setattr(PromptedGroundedOCR, "ensure_model_available", AsyncMock())


@pytest.fixture(autouse=True)
def _no_model_catalog_lookup(monkeypatch):
    """Offline tests must not query a real endpoint for its context window."""
    from unittest.mock import AsyncMock
    from pdf_ocr.inference import OpenAICompatibleClient

    monkeypatch.setattr(OpenAICompatibleClient, "context_window", AsyncMock(return_value=None))


@pytest.fixture
def client(monkeypatch, skip_model_verification):
    """A TestClient with `OCRPipeline` stubbed to skip Surya / LLM."""
    from fastapi.testclient import TestClient

    # Stub OCRPipeline before importing pdf_ocr.server (which imports it).
    class _StubPipeline:
        def __init__(self, *_, **kwargs):
            self._writer = kwargs.get("output_writer")
            self.ocr_processor = self  # has ensure_model_loaded

        async def ensure_model_loaded(self):
            return None

        async def run(self, input_path, output_path, **_):
            # Mimic the real writer's behavior just enough to make the
            # /process response have a non-empty body of the right type.
            ext = Path(output_path).suffix.lower()
            if ext == ".html":
                Path(output_path).write_text(
                    "<!doctype html><html><body>stub</body></html>",
                    encoding="utf-8",
                )
            elif ext in (".md", ".markdown"):
                Path(output_path).write_text("# stub\n\nbody\n", encoding="utf-8")
            elif ext == ".txt":
                Path(output_path).write_text("stub text body\n", encoding="utf-8")
            else:
                Path(output_path).write_bytes(b"%PDF-1.4\nstub\n%%EOF\n")
            return {0: ["stub line"]}

    import pdf_ocr.server as server_mod
    monkeypatch.setattr(server_mod, "OCRPipeline", _StubPipeline)
    # The HybridAligner / OCRProcessor / PDFHandler are instantiated by
    # the endpoint but never used by the stub — we still need them to
    # construct without side effects, which they do on import.

    return TestClient(server_mod.app)


UNSAFE_IDS = ["../x", "a/b", "..\\x", "a\\..\\..\\secret", "x.json", "", "a" * 65]


def _post_process(
    client, *, format: str | None, filename: str = "scan.pdf", text_only: bool | None = None,
):
    files = {"file": (filename, io.BytesIO(b"%PDF-1.4\ntest\n%%EOF\n"), "application/pdf")}
    data = {"client_id": "test-client"}
    if format is not None:
        data["format"] = format
    if text_only is not None:
        data["text_only"] = "true" if text_only else "false"
    return client.post("/process", files=files, data=data)


class TestProcessFormatDispatch:
    def test_default_format_is_pdf(self, client):
        resp = _post_process(client, format=None)
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("application/pdf")
        cd = resp.headers.get("content-disposition", "")
        assert ".pdf" in cd
        assert resp.content.startswith(b"%PDF-")

    def test_explicit_pdf_format(self, client):
        resp = _post_process(client, format="pdf")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("application/pdf")

    def test_html_format(self, client):
        resp = _post_process(client, format="html")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/html")
        cd = resp.headers.get("content-disposition", "")
        assert ".html" in cd
        assert b"<!doctype html>" in resp.content

    def test_md_format(self, client):
        resp = _post_process(client, format="md")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/markdown")
        cd = resp.headers.get("content-disposition", "")
        assert ".md" in cd
        assert resp.content.startswith(b"# stub")

    def test_txt_format(self, client):
        resp = _post_process(client, format="txt")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/plain")
        cd = resp.headers.get("content-disposition", "")
        assert ".txt" in cd
        assert resp.content.startswith(b"stub text")

    def test_text_only_returns_plain_text(self, client):
        # text_only forces a .txt dump even with the default (pdf) format.
        resp = _post_process(client, format=None, text_only=True)
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/plain")
        cd = resp.headers.get("content-disposition", "")
        assert "ocr_scan.txt" in cd

    def test_text_only_overrides_chosen_format(self, client):
        # Even if the dropdown said html, text_only wins → .txt.
        resp = _post_process(client, format="html", text_only=True)
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/plain")
        assert ".txt" in resp.headers.get("content-disposition", "")

    def test_unknown_format_returns_400(self, client):
        resp = _post_process(client, format="docx")
        assert resp.status_code == 400, resp.text
        assert "unsupported format" in resp.json().get("error", "")

    def test_download_filename_uses_chosen_suffix(self, client):
        # The original file is .pdf; with format=html, the download
        # should be `ocr_scan.html` (NOT `ocr_scan.pdf.html`).
        resp = _post_process(client, format="html", filename="scan.pdf")
        cd = resp.headers.get("content-disposition", "")
        assert "ocr_scan.html" in cd
        assert "ocr_scan.pdf.html" not in cd


class TestUnchangedRoutes:
    def test_index_returns_static_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "html" in resp.headers["content-type"].lower()

    def test_text_endpoint_returns_404_for_unknown_job(self, client):
        resp = client.get("/text/no-such-job")
        assert resp.status_code == 404

    @pytest.mark.parametrize("job_id", UNSAFE_IDS)
    def test_unsafe_job_ids_never_name_a_file(self, job_id):
        from pdf_ocr.server import _text_path
        assert _text_path(job_id) is None

    def test_text_endpoint_ignores_unsafe_id(self, client, tmp_path, monkeypatch):
        # A readable file one level above the temp dir must stay out of reach.
        monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path / "t"))
        (tmp_path / "t" / "text_a").mkdir(parents=True)
        (tmp_path / "secret.json").write_text("{}")
        resp = client.get("/text/a%5C..%5C..%5Csecret")
        assert resp.status_code == 404


def _post(client, *, filename: str = "scan.pdf", content_type: str = "application/pdf", body: bytes = b"%PDF-1.4\ntest\n%%EOF\n", **fields):
    """POST /process with arbitrary option fields (all stringified)."""
    files = {"file": (filename, io.BytesIO(body), content_type)}
    data = {"client_id": "test-client"}
    data.update({k: str(v) for k, v in fields.items()})
    return client.post("/process", files=files, data=data)


@pytest.mark.parametrize("client_id", UNSAFE_IDS)
def test_process_rejects_unsafe_client_id(client, client_id):
    files = {"file": ("scan.pdf", io.BytesIO(b"%PDF-1.4\n"), "application/pdf")}
    resp = client.post("/process", files=files, data={"client_id": client_id})
    assert resp.status_code in (400, 422)


class TestModelsEndpoint:
    @pytest.mark.parametrize("override, expected_endpoint, expected_key", [
        ("", "http://localhost:1234/v1", "configured-secret"),
        ("http://localhost:1234/v1/", "http://localhost:1234/v1", "configured-secret"),
        ("https://different.test/v1", "https://different.test/v1", "not-required"),
    ])
    def test_discovery_uses_existing_default_and_scopes_credentials(
        self, client, monkeypatch, override, expected_endpoint, expected_key,
    ):
        from pdf_ocr.inference import OpenAICompatibleClient

        monkeypatch.delenv("LLM_API_BASE")
        monkeypatch.delenv("LLM_MODEL")
        monkeypatch.setenv("LLM_API_KEY", "configured-secret")
        seen = []

        async def discovery(self):
            seen.append((self.config.api_base, self.config.api_key))
            return ["vision"]

        monkeypatch.setattr(OpenAICompatibleClient, "list_models", discovery)
        response = client.get("/models", params={"api_base": override})
        assert response.json() == {"endpoint": expected_endpoint, "models": ["vision"], "default": ""}
        assert seen == [(expected_endpoint, expected_key)]
        assert "configured-secret" not in response.text

    @pytest.mark.parametrize("override, expected_key", [
        ("", "configured-secret"),
        ("http://inference.test/v1/", "configured-secret"),
        ("https://different.test/v1", "not-required"),
    ])
    def test_discovery_credentials_stay_with_configured_endpoint(
        self, client, monkeypatch, override, expected_key,
    ):
        from pdf_ocr.inference import OpenAICompatibleClient

        monkeypatch.setenv("LLM_API_KEY", "configured-secret")
        seen = []

        async def discovery(self):
            seen.append(self.config.api_key)
            return ["vision"]

        monkeypatch.setattr(OpenAICompatibleClient, "list_models", discovery)
        response = client.get("/models", params={"api_base": override})
        assert response.json()["models"] == ["vision"]
        assert seen == [expected_key]
        assert "configured-secret" not in response.text

    def test_lists_loaded_models(self, client, monkeypatch):
        from pdf_ocr.inference import OpenAICompatibleClient

        async def fake_list(self):
            return ["allenai/olmocr-2-7b", "qwen/qwen3-vl-8b"]

        monkeypatch.setattr(OpenAICompatibleClient, "list_models", fake_list)
        resp = client.get("/models")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["models"] == ["allenai/olmocr-2-7b", "qwen/qwen3-vl-8b"]
        assert "endpoint" in body

    def test_fails_soft_when_endpoint_unreachable(self, client, monkeypatch):
        from pdf_ocr.inference import OpenAICompatibleClient

        async def boom(self):
            raise RuntimeError("connection refused")

        monkeypatch.setattr(OpenAICompatibleClient, "list_models", boom)
        resp = client.get("/models?api_base=http://localhost:9/v1")
        # Fails soft: 200 with empty list + error so the UI degrades to
        # manual model entry instead of breaking.
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["models"] == []
        assert "error" in body
        # Upstream error text stays in the server log, not the response.
        assert "connection refused" not in resp.text
        assert body["endpoint"] == "http://localhost:9/v1"

    @pytest.mark.parametrize("api_base, logged", [
        ("http://user:secret@llm.test:8080/v1?key=secret#secret", "http://llm.test:8080/v1"),
        ("http://[::1", "<invalid endpoint>"),
        # urlsplit's NFKC check raises with the whole netloc, password included.
        ("http://user:secret@host℀/v1", "ValueError"),
    ])
    def test_failure_log_omits_endpoint_secrets(self, client, caplog, api_base, logged):
        with caplog.at_level("WARNING", logger="pdf_ocr.server"):
            resp = client.get("/models", params={"api_base": api_base})
        assert resp.status_code == 200, resp.text
        assert logged in caplog.text
        assert "secret" not in caplog.text

    def test_failure_log_omits_upstream_exception_text(self, client, caplog, monkeypatch):
        from pdf_ocr.inference import OpenAICompatibleClient

        async def leaky(self):
            try:
                raise OSError("inner token=secret")
            except OSError as inner:
                raise RuntimeError("401 for key secret") from inner

        monkeypatch.setattr(OpenAICompatibleClient, "list_models", leaky)
        with caplog.at_level("WARNING", logger="pdf_ocr.server"):
            resp = client.get("/models", params={"api_base": "http://llm.test/v1"})
        assert resp.status_code == 200, resp.text
        assert "RuntimeError" in caplog.text
        assert "secret" not in caplog.text


class TestProcessOptions:
    def test_invalid_model_profile_400(self, client):
        response = _post(client, model_profile="unknown-preset")
        assert response.status_code == 400
        assert "Unknown model profile" in response.json()["error"]

    @pytest.mark.parametrize("engine", ["hybrid", "text", "grounded"])
    def test_model_profile_resolves_custom_server_alias(self, client, monkeypatch, engine):
        import pdf_ocr.server as server_mod

        component = (server_mod.PromptedGroundedOCR if engine == "grounded"
                     else server_mod.OCRProcessor)
        seen = []

        async def verify(backend):
            seen.append((backend.model, backend.profile.name, backend.client.image_first))

        monkeypatch.setattr(component, "ensure_model_available", verify)
        response = _post(client, engine=engine, model="local-alias",
                         model_profile=" lightonocr-3 ")
        assert response.status_code == 200, response.text
        assert seen == [("local-alias", "lightonocr-3", True)]

    def test_engine_text_dumps_txt(self, client):
        resp = _post(client, engine="text")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/plain")
        assert ".txt" in resp.headers.get("content-disposition", "")

    def test_engine_grounded_returns_pdf(self, client):
        resp = _post(client, engine="grounded", format="pdf")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("application/pdf")

    def test_invalid_engine_400(self, client):
        resp = _post(client, engine="magic")
        assert resp.status_code == 400
        assert "engine" in resp.json().get("error", "")

    def test_invalid_dense_mode_400(self, client):
        resp = _post(client, dense_mode="sometimes")
        assert resp.status_code == 400
        assert "dense_mode" in resp.json().get("error", "")

    def test_invalid_html_mode_400(self, client):
        resp = _post(client, format="html", html_mode="bogus")
        assert resp.status_code == 400
        assert "html_mode" in resp.json().get("error", "")

    def test_bad_min_confidence_400(self, client):
        resp = _post(client, min_box_confidence="high")
        assert resp.status_code == 400
        assert "min_box_confidence" in resp.json().get("error", "")

    @pytest.mark.parametrize("field, value", [
        ("page_timeout", "-1"), ("page_max_tokens", "0"),
        ("crop_timeout", "slow"), ("crop_max_tokens", "1.5"),
        ("page_timeout", "nan"), ("crop_timeout", "NaN"),
    ])
    def test_bad_llm_limit_400(self, client, field, value):
        resp = _post(client, **{field: value})
        assert resp.status_code == 400
        assert field in resp.json().get("error", "")

    def test_image_input_accepted(self, client):
        # A .png upload must not 400 on an unexpected suffix, and the
        # temp file keeps its extension so PDFHandler routes it as an image.
        resp = _post(
            client, engine="text", filename="scan.png",
            content_type="image/png", body=b"\x89PNG\r\n\x1a\n stub",
        )
        assert resp.status_code == 200, resp.text
        assert ".txt" in resp.headers.get("content-disposition", "")


def test_grounded_empty_output_returns_error_to_api_and_web(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, Mock

    from fastapi.testclient import TestClient

    import pdf_ocr.server as server_mod
    from pdf_ocr.core.grounded import GroundedResponse

    monkeypatch.setattr(
        server_mod.PromptedGroundedOCR, "ocr_document",
        AsyncMock(return_value=GroundedResponse(blocks=[], page_sizes=[(100, 100)])),
    )
    writer = Mock()
    monkeypatch.setattr(server_mod, "resolve_output_writer", lambda *a, **kw: writer)
    monkeypatch.setattr(server_mod.tempfile, "gettempdir", lambda: str(tmp_path))
    progress = AsyncMock()
    monkeypatch.setattr(server_mod.manager, "send_progress", progress)

    with TestClient(server_mod.app) as client:
        response = _post(client, engine="grounded", verify_model="false")

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert "content-disposition" not in response.headers
    error = response.json()["error"]
    assert "Grounded OCR" in error
    assert "page(s) 1" in error
    assert "engine=hybrid" in error
    assert progress.await_args.args[1:] == (f"Error: {error}", 0)
    assert all(call.args[2] < 100 for call in progress.await_args_list)
    writer.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.fixture
def recorder(monkeypatch, skip_model_verification):
    """A client whose pipeline records the kwargs `/process` forwards."""
    from fastapi.testclient import TestClient

    calls: dict = {}

    class _Rec:
        def __init__(self, *_, **kwargs):
            self.ocr_processor = self  # verify uses this (no grounded_backend attr)
            calls["init"] = kwargs

        async def ensure_model_loaded(self):
            return None

        async def run(self, input_path, output_path, **kw):
            calls["run"] = kw
            p = Path(output_path)
            if p.suffix.lower() == ".txt":
                p.write_text("t", encoding="utf-8")
            else:
                p.write_bytes(b"%PDF-1.4\n%%EOF\n")
            return {0: ["x"]}

    import pdf_ocr.server as server_mod

    monkeypatch.setattr(server_mod, "OCRPipeline", _Rec)

    async def _fake_aligner():
        return object()

    # Keep the hybrid path from loading Surya in this unit test.
    monkeypatch.setattr(server_mod, "_get_aligner", _fake_aligner)
    return TestClient(server_mod.app), calls


class TestOptionForwarding:
    def test_grounded_forwards_pages_dpi_and_concurrency(self, recorder):
        client, calls = recorder
        response = _post(client, engine="grounded", pages="2,4", dpi=300, concurrency=3)
        assert response.status_code == 200, response.text
        assert calls["run"]["pages"] == "2,4"
        backend = calls["init"]["grounded_backend"]
        assert backend.dpi == 300 and backend.concurrency == 3

    def test_endpoint_override_does_not_receive_environment_key(self, recorder, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "configured-secret")
        client, calls = recorder
        response = _post(client, engine="grounded", api_base="https://different.test/v1")
        assert response.status_code == 200, response.text
        assert calls["init"]["grounded_backend"].client.config.api_key == "not-required"

    def test_hybrid_forwards_tuning_knobs(self, recorder):
        client, calls = recorder
        resp = _post(
            client, engine="hybrid", model="my-model", dpi=300,
            refine="false", min_box_confidence="0.3", dense_mode="always",
            concurrency=5, preprocess="never",
        )
        assert resp.status_code == 200, resp.text
        run = calls["run"]
        assert run["dpi"] == 300
        assert run["refine"] is False
        assert run["min_box_confidence"] == 0.3
        assert run["dense_mode"] == "always"
        assert run["preprocess"] == "never"
        assert run["concurrency"] == 5
        assert run["text_only"] is False
        # per-request model override reached the OCRProcessor
        assert calls["init"]["ocr_processor"].model == "my-model"

    def test_hybrid_forwards_llm_limits(self, recorder):
        client, calls = recorder
        resp = _post(client, engine="hybrid", page_timeout="600", page_max_tokens="99999",
                     crop_timeout="120.5", crop_max_tokens="512")
        assert resp.status_code == 200, resp.text
        ocr = calls["init"]["ocr_processor"]
        assert ocr.PAGE_TIMEOUT_S == 600.0
        assert ocr.PAGE_MAX_TOKENS == 65536  # clamped to the server cap
        assert ocr.CROP_TIMEOUT_S == 120.5
        assert ocr.CROP_MAX_TOKENS == 512

    def test_blank_llm_limits_keep_defaults(self, recorder):
        from pdf_ocr.core.ocr import OCRProcessor

        client, calls = recorder
        resp = _post(client, engine="hybrid", page_timeout="", crop_max_tokens="")
        assert resp.status_code == 200, resp.text
        ocr = calls["init"]["ocr_processor"]
        assert ocr.PAGE_TIMEOUT_S == OCRProcessor.PAGE_TIMEOUT_S
        assert ocr.CROP_MAX_TOKENS == OCRProcessor.CROP_MAX_TOKENS

    def test_grounded_forwards_page_limits(self, recorder):
        client, calls = recorder
        resp = _post(client, engine="grounded", page_timeout="900", page_max_tokens="4096")
        assert resp.status_code == 200, resp.text
        backend = calls["init"]["grounded_backend"]
        assert backend.timeout_s == 900.0 and backend.max_tokens == 4096

    def test_blank_image_dim_uses_profile_size(self, recorder):
        client, calls = recorder
        resp = _post(client, engine="hybrid", model="paddleocr-vl-1.8", max_image_dim="")
        assert resp.status_code == 200, resp.text
        from pdf_ocr.core.profiles import resolve_profile
        # No reachable catalog: the profile size stands.
        assert calls["run"]["max_image_dim"] == resolve_profile("paddleocr-vl-1.8").max_image_dim

    def test_explicit_image_dim_is_clamped_and_forwarded(self, recorder):
        client, calls = recorder
        assert _post(client, engine="hybrid", max_image_dim="640").status_code == 200
        assert calls["run"]["max_image_dim"] == 640
        assert _post(client, engine="hybrid", max_image_dim="99999").status_code == 200
        assert calls["run"]["max_image_dim"] == 4096

    def test_text_engine_sets_text_only(self, recorder):
        client, calls = recorder
        resp = _post(client, engine="text", model="foo")
        assert resp.status_code == 200, resp.text
        assert calls["run"]["text_only"] is True
        assert calls["init"]["ocr_processor"].model == "foo"

    def test_dpi_clamped_server_side(self, recorder):
        client, calls = recorder
        # 99999 DPI is nonsense; the server clamps to the 600 ceiling.
        resp = _post(client, engine="hybrid", dpi=99999)
        assert resp.status_code == 200, resp.text
        assert calls["run"]["dpi"] == 600


async def test_send_progress_includes_stage_only_when_given():
    from unittest.mock import AsyncMock

    import pdf_ocr.server as server_mod

    ws = AsyncMock()
    manager = server_mod.ConnectionManager()
    manager.active["c"] = ws
    await manager.send_progress("c", "Detecting", 20, stage="detect")
    await manager.send_progress("c", "Initializing...", 5)
    assert ws.send_json.await_args_list[0].args[0] == {"status": "Detecting", "percent": 20, "stage": "detect"}
    assert ws.send_json.await_args_list[1].args[0] == {"status": "Initializing...", "percent": 5}


def test_a_typed_api_key_reaches_any_endpoint_and_is_never_echoed(client, monkeypatch):
    from pdf_ocr.inference import OpenAICompatibleClient

    monkeypatch.setenv("LLM_API_KEY", "configured-secret")
    seen = []

    async def discovery(self):
        seen.append(self.config.api_key)
        return ["vision"]

    monkeypatch.setattr(OpenAICompatibleClient, "list_models", discovery)
    for api_base in ("", "https://different.test/v1"):
        response = client.get("/models", params={"api_base": api_base},
                              headers={"X-LLM-API-Key": "typed-key"})
        assert response.json()["models"] == ["vision"]
        assert "typed-key" not in response.text
    assert seen == ["typed-key", "typed-key"]


@pytest.fixture
def saved_servers(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_SERVERS_FILE", str(tmp_path / "servers.json"))
    monkeypatch.setenv("OCR_ALLOWED_HOSTS", "testserver")  # TestClient's Host header
    return tmp_path / "servers.json"


def test_saved_servers_keep_keys_server_side(client, saved_servers):
    created = client.post("/servers", json={"name": "Lab", "api_base": "https://lab.test/v1/", "api_key": "sk-lab-secret"})
    assert created.status_code == 200, created.text
    server = created.json()
    assert server["api_base"] == "https://lab.test/v1" and server["key_hint"] == "…cret"
    listed = client.get("/servers")
    assert [s["id"] for s in listed.json()["servers"]] == ["env", server["id"]]
    assert "sk-lab-secret" not in listed.text and "sk-lab-secret" not in created.text

    # A kept key never follows a new host; a renamed server on the same host keeps it.
    renamed = client.put(f"/servers/{server['id']}", json={"name": "Lab GPU", "api_base": "https://lab.test/v1"})
    assert renamed.json()["has_key"] is True
    moved = client.put(f"/servers/{server['id']}", json={"name": "Lab GPU", "api_base": "https://other.test/v1"})
    assert moved.json()["has_key"] is False

    assert client.post("/servers", json={"name": "x", "api_base": "ftp://x"}).status_code == 422
    assert client.post("/servers", content='{"name":"x","api_base":"https://x.test"}',
                       headers={"Content-Type": "text/plain"}).status_code == 422
    assert client.delete(f"/servers/{server['id']}").status_code == 200
    assert client.delete(f"/servers/{server['id']}").status_code == 404
    assert client.put("/servers/env", json={"name": "x", "api_base": "https://x.test"}).status_code == 404


def test_models_and_process_resolve_a_saved_server(client, saved_servers, monkeypatch):
    from pdf_ocr.inference import OpenAICompatibleClient

    monkeypatch.setenv("LLM_MODEL", "env-model")
    server = client.post("/servers", json={"name": "Lab", "api_base": "https://lab.test/v1", "api_key": "sk-lab"}).json()
    seen = []

    async def discovery(self):
        seen.append((self.config.api_base, self.config.api_key))
        return ["m1"]

    monkeypatch.setattr(OpenAICompatibleClient, "list_models", discovery)
    data = client.get("/models", params={"server": server["id"]}).json()
    assert data["models"] == ["m1"] and data["default"] == ""
    assert seen == [("https://lab.test/v1", "sk-lab")]
    assert client.get("/models", params={"server": "missing"}).status_code == 404


def test_process_uses_the_saved_servers_url_and_key(recorder, saved_servers):
    client, calls = recorder
    server = client.post("/servers", json={"name": "Lab", "api_base": "https://lab.test/v1", "api_key": "sk-lab"}).json()
    response = _post(client, engine="grounded", server=server["id"], api_base="https://ignored.test/v1")
    assert response.status_code == 200, response.text
    config = calls["init"]["grounded_backend"].client.config
    assert (config.api_base, config.api_key) == ("https://lab.test/v1", "sk-lab")
    assert _post(client, engine="grounded", server="missing").status_code == 404


def test_ui_assets_are_revalidated(client):
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/script.js").headers["cache-control"] == "no-cache"


def test_server_management_rejects_rebound_and_cross_origin_requests(client, saved_servers, monkeypatch):
    body = {"name": "Lab", "api_base": "https://lab.test/v1"}
    rebound = client.post("/servers", json=body, headers={"Host": "evil.example:8000"})
    assert rebound.status_code == 403
    cross = client.post("/servers", json=body, headers={"Host": "127.0.0.1:8000", "Origin": "https://evil.example"})
    assert cross.status_code == 403
    same = client.post("/servers", json=body, headers={"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"})
    assert same.status_code == 200, same.text
    sid = same.json()["id"]
    assert client.delete(f"/servers/{sid}", headers={"Host": "evil.example"}).status_code == 403
    monkeypatch.setenv("OCR_ALLOWED_HOSTS", "192.168.1.20")
    assert client.delete(f"/servers/{sid}", headers={"Host": "192.168.1.20:8000"}).status_code == 200
