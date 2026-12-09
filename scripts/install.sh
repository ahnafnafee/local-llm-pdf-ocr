#!/bin/sh
# Installs the local-llm-pdf-ocr CLI and web server as a uv tool (Linux, macOS).
# Usage: curl -fsSL https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.sh | sh -s [latest|X.Y.Z]
# The body is a function so a piped shell reads the whole script before running it.
install_local_llm_pdf_ocr() (
    set -eu
    repo=ahnafnafee/local-llm-pdf-ocr
    if [ "$#" -gt 1 ]; then echo 'Usage: install.sh [latest|X.Y.Z]' >&2; exit 1; fi
    version=${1:-latest}
    if [ "$version" = latest ]; then
        url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest")
        version=${url##*/}
    fi
    version=${version#v}
    if ! printf '%s\n' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$'; then
        echo 'Use latest or a release number such as 0.4.0.' >&2
        exit 1
    fi
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$PATH"
    fi
    base="https://github.com/$repo/releases/download/v$version"
    overrides=$(mktemp)
    trap 'rm -f "$overrides"' EXIT
    curl -fsSL "$base/overrides.txt" -o "$overrides"
    # The overrides hold pyproject's [tool.uv] override-dependencies, which a wheel install ignores.
    uv tool install --force --overrides "$overrides" \
        "local-llm-pdf-ocr[web] @ $base/local_llm_pdf_ocr-$version-py3-none-any.whl"
    uv tool update-shell >/dev/null 2>&1 || true
    echo "Installed local-llm-pdf-ocr $version. Open a new terminal, then run: local-llm-pdf-ocr --help"
)
install_local_llm_pdf_ocr "$@"
