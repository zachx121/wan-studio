#!/usr/bin/env bash
# Universal ComfyUI + Wan 2.2 / Qwen-Image installer (RunPod & Google Colab compatible)
set -euo pipefail

PRESET="${1:-wan}" # none | all | comma-separated combo of wan,qwen,edit (e.g. wan,edit)
COMFYUI_DIR="${COMFYUI_DIR:-/workspace/ComfyUI}"
MODELS_DIR="${COMFYUI_MODELS_DIR:-$COMFYUI_DIR/models}"

has_preset() {
  local key="$1"
  local normalized=",$(echo "$PRESET" | tr '[:upper:]' '[:lower:]' | tr -d ' '),"
  [[ "$normalized" == *",all,"* || "$normalized" == *",$key,"* ]]
}

echo "[Wan Studio] Installing ComfyUI into: $COMFYUI_DIR (preset=$PRESET)"

if [ ! -d "$COMFYUI_DIR/.git" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
else
  git -C "$COMFYUI_DIR" pull --ff-only || true
fi

# Install ComfyUI-Manager & comfyui_controlnet_aux (for DWPreprocessor in Wan 2.2 Animate)
MANAGER_DIR="$COMFYUI_DIR/custom_nodes/ComfyUI-Manager"
if [ ! -d "$MANAGER_DIR" ]; then
  git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager.git "$MANAGER_DIR" || true
fi
CTRL_AUX_DIR="$COMFYUI_DIR/custom_nodes/comfyui_controlnet_aux"
if [ ! -d "$CTRL_AUX_DIR" ]; then
  git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux.git "$CTRL_AUX_DIR" || true
fi

python3 -m pip install -q --upgrade pip
PIP_EXTRA_ARGS=()
if [ -n "${PIP_WHEEL_CACHE:-}" ] && [ -d "${PIP_WHEEL_CACHE}" ]; then
  PIP_EXTRA_ARGS+=(--find-links "${PIP_WHEEL_CACHE}")
fi

# Preserve pre-installed CUDA PyTorch on Colab / RunPod to avoid slow 2.5GB re-downloads or CUDA mismatch
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "[Wan Studio] Preserving pre-installed CUDA PyTorch..."
  grep -viE '^(torch|torchvision|torchaudio|triton|nvidia-)([ =<>!~]|$)' "$COMFYUI_DIR/requirements.txt" > /tmp/comfy_reqs_no_torch.txt
  python3 -m pip install -q "${PIP_EXTRA_ARGS[@]}" -r /tmp/comfy_reqs_no_torch.txt psutil
else
  python3 -m pip install -q "${PIP_EXTRA_ARGS[@]}" -r "$COMFYUI_DIR/requirements.txt" psutil
fi

# Lightweight deps for comfyui_controlnet_aux (DWPreprocessor pose extraction for Wan 2.2 Animate)
# Exclude mediapipe/numpy/opencv to avoid Python 3.13 wheel failures aborting the whole pip install
if [ -f "$CTRL_AUX_DIR/requirements.txt" ]; then
  grep -viE '^(torch|torchvision|torchaudio|triton|nvidia-|opencv|numpy|mediapipe)([ =<>!~]|$)' "$CTRL_AUX_DIR/requirements.txt" > /tmp/ctrl_aux_reqs.txt || true
  python3 -m pip install -q "${PIP_EXTRA_ARGS[@]}" -r /tmp/ctrl_aux_reqs.txt || true
  python3 -m pip install -q "${PIP_EXTRA_ARGS[@]}" addict yacs omegaconf einops scikit-image fvcore timm || true
fi

mkdir -p "$MODELS_DIR/diffusion_models" "$MODELS_DIR/text_encoders" "$MODELS_DIR/vae" "$MODELS_DIR/loras" "$MODELS_DIR/clip_vision"

dl() {
  local url="$1"
  local dest="$2"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest" 2>/dev/null || stat -f%z "$dest")" -gt 1048576 ]; then
    echo "  [skip] $(basename "$dest") already exists"
    return 0
  fi
  echo "  [download] $(basename "$dest") ..."
  if command -v aria2c >/dev/null 2>&1; then
    aria2c --console-log-level=warn --summary-interval=15 -x 8 -s 8 -k 1M --continue=true -d "$(dirname "$dest")" -o "$(basename "$dest")" "$url"
  else
    curl -L --fail --retry 3 -C - -o "$dest" "$url"
  fi
}

if has_preset "wan"; then
  echo "[Wan Studio] Downloading Wan 2.2 I2V 14B FP8 + LightX2V 4-step LoRAs (Public HF)..."
  HF_WAN="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
  dl "$HF_WAN/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" "$MODELS_DIR/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
  dl "$HF_WAN/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"  "$MODELS_DIR/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
  dl "$HF_WAN/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"               "$MODELS_DIR/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
  dl "$HF_WAN/vae/wan_2.1_vae.safetensors"                                        "$MODELS_DIR/vae/wan_2.1_vae.safetensors"
  dl "$HF_WAN/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"    "$MODELS_DIR/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
  dl "$HF_WAN/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"     "$MODELS_DIR/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
fi

if has_preset "qwen" || has_preset "edit"; then
  echo "[Wan Studio] Downloading Qwen shared Text Encoder + VAE (Public HF)..."
  HF_QWEN="https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files"
  dl "$HF_QWEN/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"    "$MODELS_DIR/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
  dl "$HF_QWEN/vae/qwen_image_vae.safetensors"                         "$MODELS_DIR/vae/qwen_image_vae.safetensors"
  if has_preset "qwen"; then
    echo "[Wan Studio] Downloading Qwen-Image T2I FP8 + 4-step Lightning LoRA..."
    dl "$HF_QWEN/diffusion_models/qwen_image_fp8_e4m3fn.safetensors"     "$MODELS_DIR/diffusion_models/qwen_image_fp8_e4m3fn.safetensors"
    dl "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors" \
       "$MODELS_DIR/loras/Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors"
  fi
fi

if has_preset "edit"; then
  echo "[Wan Studio] Downloading Qwen-Image-Edit-2509 + 4-step Lightning + BFS Face-Lock + Commercial LoRAs..."
  dl "https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors" \
     "$MODELS_DIR/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors"
  dl "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors" \
     "$MODELS_DIR/loras/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"
  dl "https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/resolve/main/bfs_face_v1_qwen_image_edit_2509.safetensors" \
     "$MODELS_DIR/loras/bfs_face_v1_qwen_image_edit_2509.safetensors"
  dl "https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/resolve/main/bfs_head_v4_qwen_image_edit_2509.safetensors" \
     "$MODELS_DIR/loras/bfs_head_v4_qwen_image_edit_2509.safetensors"
  dl "https://huggingface.co/ScottzillaSystems/qwen-image-edit-plus-nsfw-lora/resolve/main/qwen-image-edit-plus-nsfw-lora.safetensors" \
     "$MODELS_DIR/loras/qwen-image-edit-plus-nsfw-lora.safetensors"
fi

if has_preset "animate"; then
  echo "[Wan Studio] Downloading Wan 2.2 Animate 14B FP8 + CLIP Vision + LightX2V 6-step LoRA..."
  dl "https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/Wan22Animate/Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors" \
     "$MODELS_DIR/diffusion_models/Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors"
  dl "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors" \
     "$MODELS_DIR/clip_vision/clip_vision_h.safetensors"
  dl "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
     "$MODELS_DIR/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
  dl "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
     "$MODELS_DIR/vae/wan_2.1_vae.safetensors"
  dl "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors" \
     "$MODELS_DIR/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
  dl "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_relight/WanAnimate_relight_lora_fp16.safetensors" \
     "$MODELS_DIR/loras/WanAnimate_relight_lora_fp16.safetensors"
fi

echo "[Wan Studio] ComfyUI setup complete!"
