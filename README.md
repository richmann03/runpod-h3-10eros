# RunPod MiniMax H3 / 10Eros Max v1.0 Simple UI

Eigenständiges RunPod-Setup für NSFW-I2V-Videos mit nativem H3-Ton auf Basis von `TenStrip/10Eros-Max`, **ohne Network Volume** (alle Modelle und Outputs liegen im temporären Pod-Storage unter `/workspace`).

## Ports
- `8080` — Vereinfachte Dark-Mode Single-Page Web-UI (startet sofort und zeigt beim Booten den Live-Download-Fortschritt)
- `8188` — ComfyUI Fallback-Interface
- `8888` — JupyterLab (`ENABLE_JUPYTER=true`)
- `22` — SSH

## Modelle (Auto-Download nach `/workspace/ComfyUI/models/`)
Über `MODEL_VARIANT` lässt sich steuern, welche Checkpoints beim Boot geladen werden:
- `MODEL_VARIANT=both` (Standard im Template):
  - `TenStrip/10Eros-Max` → `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` (`22.89 GB`, pixelgenaues First-Last-Frame-I2V)
  - `TenStrip/10Eros-Max` → `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` (`20.20 GB`, Referenz-/Kamerabewegung)
  - `Comfy-Org/MiniMax-H3` → `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`15.69 GB`)
  - `Comfy-Org/MiniMax-H3` → `minimax_h3_video_vae_fp16.safetensors` (`5.21 GB`)
  - `Comfy-Org/MiniMax-H3` → `minimax_h3_audio_vae_fp32.safetensors` (`0.61 GB`)
  - Gesamtgröße (`both` INT8): ca. `64.59 GB` (empfohlen: `150 GB` Pod-Disk)
- `MODEL_VARIANT=hybrid`: nur `hybrid` + H3-Stack (ca. `44.40 GB`)
- `MODEL_VARIANT=ref2va`: nur `ref2va_orthfix` + H3-Stack (ca. `41.70 GB`)

## Wichtige Umgebungsvariablen
- `HF_TOKEN`: Optionaler Hugging-Face-Token für höhere Download-Rate / ohne Rate-Limit
- `MODEL_VARIANT`: `both` (Standard) | `hybrid` | `ref2va`
- `HYBRID_MODEL_FILE`: Standard `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` (optional z. B. `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` für BF16 `40.22 GB`)
- `REF2VA_MODEL_FILE`: Standard `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`
- `DOWNLOAD_HYBRID`: `true` lädt `HYBRID_MODEL_FILE` zusätzlich auch bei `MODEL_VARIANT=ref2va`
- `ENABLE_JUPYTER`: `true` / `false`
- `SKIP_DOWNLOAD`: `true` überspringt den automatischen Modell-Download
- `COMFY_ARGS`: Zusätzliche CLI-Flags für ComfyUI
