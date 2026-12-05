# Start the local model server (Ollama's bundled llama.cpp server, CUDA backend).
# qwen3.5:4b Q4_K_M GGUF; 2 parallel slots x 16k context.
#
# Usage: scripts/start_server.ps1 -ModelPath <path to .gguf> [-LlamaDir <dir with llama-server.exe>]
#   Both also read env vars: TAUBENCH_MODEL_PATH, TAUBENCH_LLAMA_DIR.
#   LlamaDir defaults to the WinGet Ollama Portable install. The model has no default:
#   with Ollama it is the blob under <OLLAMA_MODELS>\blobs\ that `ollama show --modelfile qwen3.5:4b` points to.
param(
  [string]$ModelPath = $env:TAUBENCH_MODEL_PATH,
  [string]$LlamaDir = $(if ($env:TAUBENCH_LLAMA_DIR) { $env:TAUBENCH_LLAMA_DIR } else {
    "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ollama.Ollama.Portable_Microsoft.Winget.Source_8wekyb3d8bbwe\lib\ollama" })
)
if (-not $ModelPath -or -not (Test-Path $ModelPath)) {
  throw "Model GGUF not found: '$ModelPath'. Pass -ModelPath or set TAUBENCH_MODEL_PATH."
}
$d = $LlamaDir
$env:PATH = "$d\cuda_v12;$d;$env:PATH"
$env:GGML_BACKEND_PATH = "$d\cuda_v12\ggml-cuda.dll"
$root = Split-Path $PSScriptRoot -Parent
Start-Process -FilePath "$d\llama-server.exe" -WindowStyle Hidden `
  -RedirectStandardOutput "$root\llama-server.out" -RedirectStandardError "$root\llama-server.log" `
  -ArgumentList "--model `"$ModelPath`" --alias qwen3.5-4b --port 8089 --host 127.0.0.1 --no-webui -c 32768 -np 2 -ngl 99 --jinja --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on"
