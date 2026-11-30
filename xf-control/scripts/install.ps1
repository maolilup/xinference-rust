[CmdletBinding()]
param(
    [string]$InstallRoot = (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'XinferenceRust'),
    [switch]$Offline,
    [switch]$NoPath
)

$ErrorActionPreference = 'Stop'
$version = '4.2.0'
$pythonVersion = '3.12'
$controlRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$cargo = (Get-Command cargo.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$InstallRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallRoot)
New-Item -ItemType Directory -Path $InstallRoot -Force | Out-Null
$InstallRoot = (Resolve-Path -LiteralPath $InstallRoot).Path

$bin = Join-Path $InstallRoot 'bin'
$previousBin = Join-Path $InstallRoot '.previous-bin'
$marker = '.xf-managed-install'
$toolRoot = Join-Path $InstallRoot 'runtime'
$runtime = Join-Path $toolRoot 'xinference'
$staging = Join-Path $InstallRoot ('.stage-' + [Guid]::NewGuid().ToString('N'))

function Remove-InstallChild([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if ((Split-Path -Parent $item.FullName) -ne $InstallRoot -or
            ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Invalid installer cleanup path'
        }
        Remove-Item -LiteralPath $item.FullName -Recurse -Force
    }
}

function Test-Runtime {
    $pythonExe = Join-Path $runtime 'Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) { return $false }
    $probe = @'
import sys
from importlib.metadata import distributions
from pathlib import Path

site = Path(sys.executable).parent.parent / "Lib/site-packages"
packages = {d.metadata["Name"].lower(): d.version for d in distributions(path=[site])}
package = site / "xinference"
assert ".".join(map(str, sys.version_info[:2])) == sys.argv[1]
assert packages.get("xinference") == sys.argv[2] and packages.get("torch")
assert (package / "model/llm/models").is_dir()
assert (package / "ui/web/dist/index.html").is_file()
'@
    try {
        $probe | & $pythonExe -I -S -B - $pythonVersion $version 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Get-CompatibleUv {
    $privateUv = Join-Path $InstallRoot 'uv/uv.exe'
    $uv = if (Test-Path -LiteralPath $privateUv -PathType Leaf) {
        $privateUv
    } else {
        (Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    }
    if ($uv -and ((& $uv tool install --help) -match '--torch-backend')) { return $uv }
    if ($Offline) { throw 'Offline installation requires uv with support for --torch-backend' }
    $previous = $env:UV_UNMANAGED_INSTALL
    try {
        $env:UV_UNMANAGED_INSTALL = Split-Path -Parent $privateUv
        $content = Invoke-RestMethod 'https://astral.sh/uv/0.11.26/install.ps1'
        & ([scriptblock]::Create($content)) | Out-Host
    } finally {
        $env:UV_UNMANAGED_INSTALL = $previous
    }
    if (-not (Test-Path -LiteralPath $privateUv -PathType Leaf)) { throw 'uv installation failed' }
    return $privateUv
}

$lock = [IO.File]::Open((Join-Path $InstallRoot 'install.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    foreach ($dir in @($bin, $previousBin)) {
        if ((Test-Path -LiteralPath $dir) -and
            -not (Test-Path -LiteralPath (Join-Path $dir $marker) -PathType Leaf)) {
            throw "An unmanaged directory is already present at $dir. Choose a dedicated InstallRoot."
        }
    }
    if (Test-Path -LiteralPath $previousBin) {
        if (Test-Path -LiteralPath $bin) { Remove-InstallChild $previousBin }
        else { [IO.Directory]::Move($previousBin, $bin) }
    }
    $installedExe = Join-Path $bin 'xf-server.exe'
    if (Get-Process xf-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $installedExe }) {
        throw 'Close the xf-server instance from this installation before updating it.'
    }

    $uv = Get-CompatibleUv
    if (-not (Test-Runtime)) {
        if ((Test-Path -LiteralPath $bin) -and (Test-Path -LiteralPath $runtime)) {
            throw 'Installed Python runtime failed validation. Choose a separate InstallRoot to prepare a replacement.'
        }
        $runtimeArgs = @('tool', 'install', '--no-config', '--managed-python', '--python', $pythonVersion,
            '--torch-backend', 'auto', '--reinstall', "xinference==$version")
        if ($Offline) { $runtimeArgs += '--offline' }
        $previousToolDir = $env:UV_TOOL_DIR
        $previousToolBin = $env:UV_TOOL_BIN_DIR
        $previousPythonDir = $env:UV_PYTHON_INSTALL_DIR
        try {
            $env:UV_TOOL_DIR = $toolRoot
            $env:UV_TOOL_BIN_DIR = Join-Path $InstallRoot 'runtime-commands'
            $env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallRoot 'python'
            & $uv @runtimeArgs
            if ($LASTEXITCODE -ne 0) { throw 'Could not install the Xinference Python runtime' }
        } finally {
            $env:UV_TOOL_DIR = $previousToolDir
            $env:UV_TOOL_BIN_DIR = $previousToolBin
            $env:UV_PYTHON_INSTALL_DIR = $previousPythonDir
        }
        if (-not (Test-Runtime)) { throw 'The installed Python runtime, catalog, or Web UI failed validation' }
    } else {
        Write-Host "Using the installed Xinference $version Python runtime."
    }

    $cargoArgs = @('install', '--path', (Join-Path $controlRoot 'crates/xf-server'),
        '--locked', '--bin', 'xf-server', '--root', $staging, '--target-dir', (Join-Path $controlRoot 'target'))
    if ($Offline) { $cargoArgs += '--offline' }
    & $cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw 'Could not compile xf-server' }

    $stageBin = Join-Path $staging 'bin'
    $adapter = Join-Path $stageBin 'python/xf_adapter'
    $tools = Join-Path $stageBin 'tools'
    New-Item -ItemType Directory -Path $adapter, $tools -Force | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $controlRoot 'python/xf_adapter') -File -Filter '*.py' |
        Copy-Item -Destination $adapter
    if (-not (Test-Path -LiteralPath (Join-Path $adapter '__main__.py') -PathType Leaf)) {
        throw 'The source checkout does not contain the Python adapter'
    }
    Copy-Item -LiteralPath $uv -Destination (Join-Path $tools 'uv.exe')
    New-Item -ItemType File -Path (Join-Path $stageBin $marker) | Out-Null

    if (Test-Path -LiteralPath $bin) { [IO.Directory]::Move($bin, $previousBin) }
    try {
        [IO.Directory]::Move($stageBin, $bin)
    } catch {
        if (Test-Path -LiteralPath $previousBin) { [IO.Directory]::Move($previousBin, $bin) }
        throw
    }
    Remove-InstallChild $previousBin
    if (-not $NoPath) {
        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        $entries = @($userPath -split ';' | Where-Object {
            $_ -and [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') -ne $bin.TrimEnd('\')
        })
        [Environment]::SetEnvironmentVariable('Path', ((@($bin) + $entries) -join ';'), 'User')
        $env:Path = (@($bin) + @($env:Path -split ';' | Where-Object { $_ -and $_ -ne $bin })) -join ';'
    }
    Write-Host "Installed $installedExe"
} finally {
    try { Remove-InstallChild $staging } finally { $lock.Dispose() }
}
