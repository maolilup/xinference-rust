param([switch]$Offline)

$ErrorActionPreference = 'Stop'
$controlRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$checkoutRoot = Split-Path -Parent $controlRoot
$cargoRoot = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$cargoRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($cargoRoot)
$sysroot = rustc --print sysroot
if ($LASTEXITCODE -ne 0) { throw 'Could not determine the Rust sysroot' }

$separator = [char]31
$previousFlags = $env:CARGO_ENCODED_RUSTFLAGS
$flags = @(
    if ($null -ne $previousFlags) {
        $previousFlags -split $separator | Where-Object { $_ }
    } elseif ($env:RUSTFLAGS) {
        $env:RUSTFLAGS -split ' ' | Where-Object { $_ }
    }
)
$roots = [ordered]@{
    '/src/xf-rust' = $checkoutRoot
    '/src/cargo' = $cargoRoot
    '/src/rust' = $sysroot
}
foreach ($entry in $roots.GetEnumerator()) {
    $flags += "--remap-path-prefix=$($entry.Value)=$($entry.Key)"
    $slashPath = $entry.Value.Replace('\', '/')
    if ($slashPath -cne $entry.Value) {
        $flags += "--remap-path-prefix=$slashPath=$($entry.Key)"
    }
}

$cargoArgs = @('build', '--locked', '--release', '--bin', 'xf-server',
    '--manifest-path', (Join-Path $controlRoot 'Cargo.toml'))
if ($Offline) { $cargoArgs += '--offline' }
try {
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join $separator
    cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw "Cargo exited with code $LASTEXITCODE" }
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $previousFlags
}
