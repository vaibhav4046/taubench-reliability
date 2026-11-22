# Start the local model server (Ollama's bundled llama.cpp server, CUDA backend).
# qwen3.5:4b Q4_K_M GGUF from the Ollama store; 2 parallel slots x 16k context.
$d = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ollama.Ollama.Portable_Microsoft.Winget.Source_8wekyb3d8bbwe\lib\ollama"
$env:PATH = "$d\cuda_v12;$d;$env:PATH"
$env:GGML_BACKEND_PATH = "$d\cuda_v12\ggml-cuda.dll"
$model = "D:\ollama\models\blobs\sha256-a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50"
$root = Split-Path $PSScriptRoot -Parent
Start-Process -FilePath "$d\llama-server.exe" -WindowStyle Hidden `
  -RedirectStandardOutput "$root\llama-server.out" -RedirectStandardError "$root\llama-server.log" `
  -ArgumentList "--model $model --alias qwen3.5-4b --port 8089 --host 127.0.0.1 --no-webui -c 32768 -np 2 -ngl 99 --jinja --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on"
