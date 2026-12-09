# Installs the local-llm-pdf-ocr CLI and web server as a uv tool (Windows).
# Usage: & ([scriptblock]::Create((irm https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.ps1))) [latest|X.Y.Z]
param(
    [ValidatePattern('^(latest|v?[0-9]+\.[0-9]+\.[0-9]+)$')]
    [string]$Version = 'latest'
)

# A child scope keeps these settings out of the caller's session when run through iex.
& {
    $ErrorActionPreference = 'Stop'
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 'Tls12'
    $repo = 'ahnafnafee/local-llm-pdf-ocr'
    if ($Version -eq 'latest') {
        $Version = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name
    }
    $Version = $Version.TrimStart('v')
    if (-not (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue)) {
        powershell -NoProfile -ExecutionPolicy ByPass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
        if ($LASTEXITCODE) { throw 'Could not install uv.' }
        $env:Path = "$HOME\.local\bin;$env:Path"
    }
    $base = "https://github.com/$repo/releases/download/v$Version"
    $overrides = New-TemporaryFile
    try {
        # The overrides hold pyproject's [tool.uv] override-dependencies, which a wheel install ignores.
        Invoke-WebRequest -UseBasicParsing "$base/overrides.txt" -OutFile $overrides.FullName
        uv tool install --force --overrides $overrides.FullName "local-llm-pdf-ocr[web] @ $base/local_llm_pdf_ocr-$Version-py3-none-any.whl"
        if ($LASTEXITCODE) { throw "Could not install local-llm-pdf-ocr $Version." }
        uv tool update-shell *> $null
        Write-Output "Installed local-llm-pdf-ocr $Version. Open a new terminal, then run: local-llm-pdf-ocr --help"
    } finally {
        Remove-Item -LiteralPath $overrides.FullName -ErrorAction SilentlyContinue
    }
}
