param(
    [int]$Port = 3001,
    [switch]$Setup,
    [switch]$OpenBrowser,
    [string]$Proxy = "http://127.0.0.1:7897"
)

Set-Location "C:\weishu\Stronghold-Protocol"

if ($Setup) {
    if ($Proxy) {
        $env:HTTP_PROXY = $Proxy
        $env:HTTPS_PROXY = $Proxy
    }
    node tools/setup.mjs --no-local --no-scenes
}

$env:PORT = "$Port"
if (-not $OpenBrowser) {
    $env:SP_NO_BROWSER = "1"
}
node server/index.js
