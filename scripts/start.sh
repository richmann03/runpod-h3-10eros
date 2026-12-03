#!/usr/bin/env bash
set -euo pipefail

WS="${WORKSPACE:-/workspace}"
COMFY="$WS/ComfyUI"
MODELS="$COMFY/models"
OUTPUTS="$WS/outputs"

ENABLE_JUPYTER="${ENABLE_JUPYTER:-true}"
JUPYTER_PASSWORD="${JUPYTER_PASSWORD:-}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-false}"
MODEL_FILE="${MODEL_FILE:-10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors}"
COMFY_ARGS="${COMFY_ARGS:-}"

mkdir -p "$WS" "$WS/.cache/huggingface/xet" "$WS/.tmp"
date +%s > /tmp/pod_start_epoch

export HF_HOME="$WS/.cache/huggingface"
export HF_XET_CACHE="$WS/.cache/huggingface/xet"
export TMPDIR="$WS/.tmp"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "[start] Disk space check:"
df -h "$WS" / || true

if [[ -n "${PUBLIC_KEY:-}" ]]; then
  mkdir -p ~/.ssh && chmod 700 ~/.ssh
  if ! grep -qxF "$PUBLIC_KEY" ~/.ssh/authorized_keys 2>/dev/null; then
    echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
  fi
  chmod 600 ~/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1 || true
  /usr/sbin/sshd || echo "[start] sshd failed to start (continuing)"
fi

if [[ ! -f "$COMFY/main.py" ]]; then
  echo "[start] First boot: copying ComfyUI to $COMFY ..."
  mkdir -p "$COMFY"
  cp -an /opt/ComfyUI/. "$COMFY/"
fi

mkdir -p \
  "$MODELS/diffusion_models" \
  "$MODELS/text_encoders" \
  "$MODELS/vae" \
  "$MODELS/loras" \
  "$MODELS/vae_approx" \
  "$COMFY/output" \
  "$COMFY/input" \
  "$COMFY/user" \
  "$OUTPUTS"

if [[ "${ENABLE_JUPYTER,,}" == "true" || "$ENABLE_JUPYTER" == "1" ]]; then
  echo "[start] Starting JupyterLab on port 8888"
  (cd "$WS" && nohup jupyter lab --ip='*' --port=8888 --no-browser --allow-root \
    --IdentityProvider.token="$JUPYTER_PASSWORD" --ServerApp.password='' \
    --ServerApp.allow_origin='*' --ServerApp.allow_remote_access=True \
    --ServerApp.disable_check_xsrf=True --ServerApp.root_dir="$WS" \
    > /var/log/jupyter.log 2>&1 &)
fi

if [[ "${SKIP_DOWNLOAD,,}" == "true" || "$SKIP_DOWNLOAD" == "1" ]]; then
  cat > /tmp/download_status.json <<'JSON'
{"state":"done","total_bytes":0,"downloaded_bytes":0,"percent":100.0,"speed_mb_s":0.0,"eta_seconds":0,"free_bytes":null,"files":[],"message":"SKIP_DOWNLOAD=true"}
JSON
else
  cat > /tmp/download_status.json <<'JSON'
{"state":"downloading","total_bytes":41697581487,"downloaded_bytes":0,"percent":0.0,"speed_mb_s":0.0,"eta_seconds":null,"free_bytes":null,"files":[],"message":"Initialisiere Modell-Download..."}
JSON
fi

echo "[start] Starting Simple Web-UI on port 8080"
(
  cd /opt/app
  export COMFY_DIR="$COMFY"
  export OUTPUTS_DIR="$OUTPUTS"
  export BOOT_EPOCH_FILE="/tmp/pod_start_epoch"
  export DOWNLOAD_STATUS_FILE="/tmp/download_status.json"
  export COMFY_URL="http://127.0.0.1:8188"
  export DEFAULT_MODEL_FILE="$MODEL_FILE"
  nohup uvicorn app.main:app --host 0.0.0.0 --port 8080 --log-level info > /var/log/webui.log 2>&1 &
)

if [[ "${SKIP_DOWNLOAD,,}" != "true" && "$SKIP_DOWNLOAD" != "1" ]]; then
  export WORKSPACE="$WS"
  export MODEL_FILE="$MODEL_FILE"
  export DOWNLOAD_STATUS_FILE="/tmp/download_status.json"
  python3 /opt/app/scripts/download_models.py || echo "[start] Warning: model download finished with errors (check /tmp/download_status.json)"
fi

cd "$COMFY"
echo "[start] Starting ComfyUI on port 8188 from $COMFY"
# shellcheck disable=SC2086
exec python main.py --listen 0.0.0.0 --port 8188 --enable-cors-header $COMFY_ARGS
