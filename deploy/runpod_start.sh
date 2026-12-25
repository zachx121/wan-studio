#!/usr/bin/env bash
# RunPod one-command launcher for Wan Studio (:7860) + Native ComfyUI (:8188)
# Expose HTTP ports 7860 and 8188 in your RunPod template.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"
export COMFYUI_MODELS_DIR="${COMFYUI_MODELS_DIR:-$COMFYUI_DIR/models}"
export STUDIO_OUTPUTS_DIR="${STUDIO_OUTPUTS_DIR:-$COMFYUI_DIR/output}"
export STUDIO_INPUTS_DIR="${STUDIO_INPUTS_DIR:-$COMFYUI_DIR/input}"
export STUDIO_HOST="0.0.0.0"
export STUDIO_PORT="${STUDIO_PORT:-7860}"
export COMFYUI_API_URL="http://127.0.0.1:8188"

# Auto-detect RunPod proxy URL for the "Open ComfyUI Canvas" button
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  export COMFYUI_PUBLIC_URL="https://${RUNPOD_POD_ID}-8188.proxy.runpod.net"
  STUDIO_PUBLIC_URL="https://${RUNPOD_POD_ID}-${STUDIO_PORT}.proxy.runpod.net"
else
  export COMFYUI_PUBLIC_URL="${COMFYUI_PUBLIC_URL:-http://127.0.0.1:8188}"
  STUDIO_PUBLIC_URL="http://127.0.0.1:${STUDIO_PORT}"
fi

# Install ComfyUI + default Wan 2.2 pack if not already installed
MODEL_PRESET="${MODEL_PRESET:-wan}"
if [ ! -f "$COMFYUI_DIR/main.py" ]; then
  bash "$SCRIPT_DIR/install_comfyui.sh" "$MODEL_PRESET"
fi

echo "============================================================"
echo "  Wan Studio (Custom UI):  $STUDIO_PUBLIC_URL"
echo "  Native ComfyUI Canvas:   $COMFYUI_PUBLIC_URL"
echo "============================================================"

# Start ComfyUI backend in background
nohup python3 "$COMFYUI_DIR/main.py" \
  --listen 0.0.0.0 \
  --port 8188 \
  --enable-cors-header "*" \
  > /workspace/comfyui.log 2>&1 &

# Wait briefly for ComfyUI to initialize
sleep 3

# Launch Wan Studio frontend/gateway
cd "$REPO_DIR"
exec python3 -u -m studio.server
