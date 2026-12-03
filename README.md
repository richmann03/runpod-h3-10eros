# RunPod MiniMax H3 / 10Eros Max v1.0 Simple UI

Eigenständiges RunPod-Setup für NSFW-I2V-Videos mit nativem H3-Ton auf Basis von `TenStrip/10Eros-Max` (`10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`), **ohne Network Volume** (alle Modelle und Outputs liegen im temporären Pod-Storage unter `/workspace`).

## Ports
- `8080` — Vereinfachte Dark-Mode Single-Page Web-UI (startet sofort und zeigt beim Booten den Live-Download-Fortschritt)
- `8188` — ComfyUI Fallback-Interface
- `8888` — JupyterLab (`ENABLE_JUPYTER=true`)
- `22` — SSH

## Modelle (Auto-Download nach `/workspace/ComfyUI/models/`)
- `TenStrip/10Eros-Max` → `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` (`20.20 GB`)
- `Comfy-Org/MiniMax-H3` → `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`15.69 GB`)
- `Comfy-Org/MiniMax-H3` → `minimax_h3_video_vae_fp16.safetensors` (`5.21 GB`)
- `Comfy-Org/MiniMax-H3` → `minimax_h3_audio_vae_fp32.safetensors` (`0.61 GB`)

Gesamtgröße: ca. `41.70 GB` (passt mit großzügigem Puffer auf `120 GB` Volume Disk).

## Wichtige Umgebungsvariablen
- `HF_TOKEN`: Optionaler Hugging-Face-Token für höhere Download-Rate / ohne Rate-Limit
- `MODEL_FILE`: Standard `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`
- `ENABLE_JUPYTER`: `true` / `false`
- `SKIP_DOWNLOAD`: `true` überspringt den automatischen Modell-Download
- `COMFY_ARGS`: Zusätzliche CLI-Flags für ComfyUI
