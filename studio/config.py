"""Configuration and public HuggingFace model registry for Wan Studio."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
WORKFLOWS_DIR = BASE_DIR / "workflows"

# Runtime directories (auto-adapt to RunPod /workspace, Colab /content, Roop shared outputs, or local)
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", str(BASE_DIR / "comfyui_data"))).resolve()
MODELS_DIR = Path(os.environ.get("COMFYUI_MODELS_DIR", str(COMFYUI_DIR / "models"))).resolve()
OUTPUTS_DIR = Path(os.environ.get("WAN_OUTPUT_DIR") or os.environ.get("STUDIO_OUTPUTS_DIR", str(COMFYUI_DIR / "output"))).resolve()
INPUTS_DIR = Path(os.environ.get("WAN_INPUT_DIR") or os.environ.get("STUDIO_INPUTS_DIR", str(COMFYUI_DIR / "input"))).resolve()

STUDIO_HOST = os.environ.get("STUDIO_HOST", "0.0.0.0")
STUDIO_PORT = int(os.environ.get("STUDIO_PORT", "7860"))

# Internal ComfyUI API endpoint (for backend calls)
COMFYUI_API_URL = os.environ.get("COMFYUI_API_URL", "http://127.0.0.1:8188").rstrip("/")
# Public ComfyUI Canvas URL (for "Open ComfyUI Canvas" button in browser)
COMFYUI_PUBLIC_URL = os.environ.get("COMFYUI_PUBLIC_URL", "http://127.0.0.1:8188").rstrip("/")

# Optional Civitai token for gated/NSFW community LoRAs
CIVITAI_API_TOKEN = os.environ.get("CIVITAI_API_TOKEN", "").strip()

# Ensure local fallback directories exist
for _d in (OUTPUTS_DIR, INPUTS_DIR, MODELS_DIR / "loras", MODELS_DIR / "diffusion_models", MODELS_DIR / "text_encoders", MODELS_DIR / "vae", MODELS_DIR / "clip_vision", MODELS_DIR / "checkpoints"):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


# Verified public (no-login) HuggingFace model presets
MODEL_PACKS = {
    "wan22_i2v": {
        "name": "Wan 2.2 I2V 14B FP8 + 4步加速套件",
        "desc": "支持单图图生视频 (I2V) 与首尾帧过渡 (FLF2V)，含 High/Low Noise 14B FP8 + UMT5 + VAE + LightX2V 4步 LoRA",
        "total_gb": 35.4,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "size_gb": 13.31,
            },
            {
                "subdir": "diffusion_models",
                "filename": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "size_gb": 13.31,
            },
            {
                "subdir": "text_encoders",
                "filename": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "size_gb": 6.27,
            },
            {
                "subdir": "vae",
                "filename": "wan_2.1_vae.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
                "size_gb": 0.24,
            },
            {
                "subdir": "loras",
                "filename": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "size_gb": 1.14,
            },
            {
                "subdir": "loras",
                "filename": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "size_gb": 1.14,
            },
        ],
    },
    "qwen_image": {
        "name": "Qwen-Image FP8 文生图 + 4步加速套件",
        "desc": "中英双语精准出图，适合先生成角色设定/服装/场景底图，再一键送入 Wan 2.2 首尾帧",
        "total_gb": 28.8,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "qwen_image_fp8_e4m3fn.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors",
                "size_gb": 19.03,
            },
            {
                "subdir": "text_encoders",
                "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "size_gb": 8.74,
            },
            {
                "subdir": "vae",
                "filename": "qwen_image_vae.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
                "size_gb": 0.24,
            },
            {
                "subdir": "loras",
                "filename": "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
                "url": "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
                "size_gb": 0.79,
            },
        ],
    },
    "qwen_image_edit": {
        "name": "Qwen-Image-Edit-2509 多图融合换装/三视图套件",
        "desc": "支持多参考图融合（人物+服装+三视图+BFS锁脸），复用 Qwen 2.5 VL + VAE，内置 4步加速 LoRA",
        "total_gb": 21.5,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "qwen_image_edit_2509_fp8_e4m3fn.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors",
                "size_gb": 19.03,
            },
            {
                "subdir": "text_encoders",
                "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "size_gb": 8.74,
            },
            {
                "subdir": "vae",
                "filename": "qwen_image_vae.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
                "size_gb": 0.24,
            },
            {
                "subdir": "loras",
                "filename": "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
                "url": "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
                "size_gb": 0.79,
            },
            {
                "subdir": "loras",
                "filename": "qwen-image-edit-plus-nsfw-lora.safetensors",
                "url": "https://huggingface.co/ScottzillaSystems/qwen-image-edit-plus-nsfw-lora/resolve/main/qwen-image-edit-plus-nsfw-lora.safetensors",
                "size_gb": 0.59,
                "optional": True,
            },
            {
                "subdir": "loras",
                "filename": "bfs_head_v4_qwen_image_edit_2509.safetensors",
                "url": "https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/resolve/main/bfs_head_v4_qwen_image_edit_2509.safetensors",
                "size_gb": 0.14,
                "optional": True,
            },
            {
                "subdir": "loras",
                "filename": "bfs_face_v1_qwen_image_edit_2509.safetensors",
                "url": "https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/resolve/main/bfs_face_v1_qwen_image_edit_2509.safetensors",
                "size_gb": 0.56,
            },
        ],
    },
    "wan22_animate": {
        "name": "Wan 2.2 Animate 14B 动作迁移 / 舞蹈驱动套件",
        "desc": "1 张人物照 + 1 段舞蹈参考视频驱动动作与表情（支持 LightX2V 6步加速 LoRA 与原视频音轨保留）",
        "total_gb": 22.8,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors",
                "url": "https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/Wan22Animate/Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors",
                "size_gb": 14.3,
            },
            {
                "subdir": "clip_vision",
                "filename": "clip_vision_h.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
                "size_gb": 1.26,
            },
            {
                "subdir": "text_encoders",
                "filename": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "size_gb": 6.27,
            },
            {
                "subdir": "vae",
                "filename": "wan_2.1_vae.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
                "size_gb": 0.24,
            },
            {
                "subdir": "loras",
                "filename": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                "url": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                "size_gb": 0.69,
            },
            {
                "subdir": "loras",
                "filename": "WanAnimate_relight_lora_fp16.safetensors",
                "url": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_relight/WanAnimate_relight_lora_fp16.safetensors",
                "size_gb": 0.65,
                "optional": True,
            },
        ],
    },
    "scail2": {
        "name": "SCAIL-2 14B 新一代动作迁移 / 实景换人套件 (2026 推荐)",
        "desc": "端到端无骨架动作迁移 + SAM 3.1 实景房间融合 + DPO 精修 + LightX2V 10步甜点加速，人物/服装/手指/光影全面超越 Wan 2.2 Animate",
        "total_gb": 29.0,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/SCAIL-2/resolve/main/diffusion_models/wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
                "size_gb": 16.48,
            },
            {
                "subdir": "loras",
                "filename": "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
                "url": "https://huggingface.co/Comfy-Org/SCAIL-2/resolve/main/loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
                "size_gb": 1.14,
            },
            {
                "subdir": "checkpoints",
                "filename": "sam3.1_multiplex_fp16.safetensors",
                "url": "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors",
                "size_gb": 1.63,
            },
            {
                "subdir": "text_encoders",
                "filename": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "size_gb": 6.27,
            },
            {
                "subdir": "vae",
                "filename": "wan_2.1_vae.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
                "size_gb": 0.24,
            },
            {
                "subdir": "clip_vision",
                "filename": "clip_vision_h.safetensors",
                "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
                "size_gb": 1.26,
            },
            {
                "subdir": "loras",
                "filename": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                "url": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                "size_gb": 0.69,
            },
        ],
    },
    "minimax_h3": {
        "name": "MiniMax-H3 Ref2VA 33B 全模态动作参考 + 8步 Turbo 套件",
        "desc": "原生 24fps 音画同步 + 多参考图/参考视频融合（int8_convrot 量化 + Qwen3-VL-32B NVFP4 + LightX2V 8步 v1.1 768p LoRA，需 40GB+ 显存）",
        "total_gb": 39.1,
        "files": [
            {
                "subdir": "diffusion_models",
                "filename": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "size_gb": 19.53,
            },
            {
                "subdir": "text_encoders",
                "filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "size_gb": 14.61,
            },
            {
                "subdir": "vae",
                "filename": "minimax_h3_video_vae_int8_convrot.safetensors",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                "size_gb": 2.62,
            },
            {
                "subdir": "vae",
                "filename": "minimax_h3_audio_vae_fp32.safetensors",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors",
                "size_gb": 0.56,
            },
            {
                "subdir": "loras",
                "filename": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                "url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                "size_gb": 1.82,
            },
            {
                "subdir": "loras",
                "filename": "h3_character_swap_v1.5.safetensors",
                "url": "https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA/resolve/main/h3_character_swap_v1.5.safetensors",
                "size_gb": 0.15,
                "optional": True,
            },
        ],
    },
}

DEFAULT_WAN_MODELS = {
    "high_noise_unet": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "low_noise_unet": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    "text_encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae": "wan_2.1_vae.safetensors",
    "lightning_high_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    "lightning_low_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
}

DEFAULT_QWEN_MODELS = {
    "unet": "qwen_image_fp8_e4m3fn.safetensors",
    "text_encoder": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lightning_lora": "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
}

DEFAULT_QWEN_EDIT_MODELS = {
    "unet": "qwen_image_edit_2509_fp8_e4m3fn.safetensors",
    "text_encoder": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lightning_lora": "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
    "unrestricted_lora": "qwen-image-edit-plus-nsfw-lora.safetensors",
    "bfs_face_lora": "bfs_face_v1_qwen_image_edit_2509.safetensors",
}

DEFAULT_WAN_ANIMATE_MODELS = {
    "unet": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors",
    "text_encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae": "wan_2.1_vae.safetensors",
    "clip_vision": "clip_vision_h.safetensors",
    "lightning_lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "relight_lora": "WanAnimate_relight_lora_fp16.safetensors",
}

DEFAULT_SCAIL2_MODELS = {
    "unet": "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
    "dpo_lora": "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
    "lightning_lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "sam3_ckpt": "sam3.1_multiplex_fp16.safetensors",
    "text_encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae": "wan_2.1_vae.safetensors",
    "clip_vision": "clip_vision_h.safetensors",
}

DEFAULT_MINIMAX_H3_MODELS = {
    "unet": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "text_encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "turbo_lora": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
    "charswap_lora": "h3_character_swap_v1.5.safetensors",
}
