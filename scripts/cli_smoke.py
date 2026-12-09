"""Smoke-test an installed `local-llm-pdf-ocr` command on this OS.

Checks --help, that `serve` brings up the dashboard and its API, and that an
OCR run against an unreachable server fails with a clean error, not a traceback.
Standard library only, so it runs before or after installing the tool.

    uv run --no-project python scripts/cli_smoke.py local-llm-pdf-ocr
    uv run --no-project python scripts/cli_smoke.py uv run local-llm-pdf-ocr
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def command(args: list[str]) -> list[str]:
    exe = shutil.which(args[0])
    if not exe:
        sys.exit(f"FAIL: {args[0]!r} is not on PATH")
    return [exe, *args[1:]]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        # uv and console-script launchers start a child Python; end the whole tree.
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=30)


def check_help(cli: list[str]) -> None:
    out = subprocess.run([*cli, "--help"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "serve" in out.stdout, "--help does not mention the serve command"
    print("ok: --help")


def check_serve(cli: list[str]) -> None:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "OCR_SERVERS_FILE": str(Path(os.environ.get("RUNNER_TEMP", REPO)) / "smoke-servers.json")}
    proc = subprocess.Popen([*cli, "serve", "--no-open", "--port", str(port)], env=env,
                            start_new_session=os.name != "nt")
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                page = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
                break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError(f"serve exited with {proc.returncode} before answering")
                if time.monotonic() > deadline:
                    raise AssertionError("serve did not answer within 180 s")
                time.sleep(1)
        assert "Searchable PDFs" in page, "dashboard page did not render"
        servers = json.load(urllib.request.urlopen(base + "/servers", timeout=10))["servers"]
        assert servers and servers[0]["id"] == "env", servers
        print(f"ok: serve on port {port}")
    finally:
        stop(proc)


def check_clean_failure(cli: list[str]) -> None:
    sample = REPO / "examples" / "digital.pdf"
    out_file = Path(os.environ.get("RUNNER_TEMP", REPO)) / "smoke_ocr.txt"
    out = subprocess.run([*cli, str(sample), str(out_file), "--text-only", "--api-base", "http://127.0.0.1:9/v1",
                          "--model", "smoke-model"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 1, f"expected exit 1, got {out.returncode}: {out.stderr}"
    assert "Traceback" not in out.stderr, out.stderr
    assert "Error:" in out.stderr, out.stderr
    print("ok: unreachable server fails cleanly")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cli = command(sys.argv[1:])
    check_help(cli)
    check_serve(cli)
    check_clean_failure(cli)
    print("CLI smoke test passed")
