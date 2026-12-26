"""Official native ComfyUI API workflow builders for Wan 2.2 I2V / FLF2V and Qwen-Image T2I."""
import random
from typing import Any, Dict, List, Optional

from .config import DEFAULT_QWEN_EDIT_MODELS, DEFAULT_QWEN_MODELS, DEFAULT_WAN_ANIMATE_MODELS, DEFAULT_WAN_MODELS


def _normalize_seed(seed: Optional[int]) -> int:
    if seed is None or int(seed) < 0:
        return random.randint(1, 2**48 - 1)
    return int(seed)


def _attach_lora_chain(
    prompt: Dict[str, Any],
    start_node_id: int,
    model_ref: List[Any],
    loras: List[Dict[str, Any]],
) -> tuple[List[Any], int]:
    """Attach a chain of LoraLoaderModelOnly nodes to a diffusion model output."""
    cur_ref = model_ref
    nid = start_node_id
    for item in loras:
        name = (item.get("name") or "").strip()
        strength = float(item.get("strength", 1.0))
        if not name or strength == 0:
            continue
        prompt[str(nid)] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": name,
                "strength_model": strength,
                "model": cur_ref,
            },
        }
        cur_ref = [str(nid), 0]
        nid += 1
    return cur_ref, nid


def build_wan22_i2v_workflow(
    start_image: str,
    positive_prompt: str,
    negative_prompt: str = "",
    end_image: Optional[str] = None,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    fps: int = 16,
    use_lightning: bool = True,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 5.0,
    seed: Optional[int] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "wan22/Wan22_I2V",
) -> Dict[str, Any]:
    """
    Build native ComfyUI API workflow for Wan 2.2 14B MoE I2V (or First-Last-Frame FLF2V).
    Uses official ComfyUI native nodes:
      - UNETLoader, CLIPLoader (type="wan"), VAELoader, LoraLoaderModelOnly, ModelSamplingSD3
      - WanImageToVideo (when end_image is None) OR WanFirstLastFrameToVideo (when end_image is set)
      - Dual KSamplerAdvanced (High Noise -> Low Noise)
      - VAEDecode -> CreateVideo -> SaveVideo
    """
    m = {**DEFAULT_WAN_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    total_steps = int(steps) if steps else (4 if use_lightning else 20)
    split_step = max(1, total_steps // 2)
    actual_cfg = float(cfg) if cfg is not None else (1.0 if use_lightning else 3.5)

    default_neg = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
        "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
        "杂乱的背景，三条腿，背景人很多，倒着走"
    )
    neg_text = negative_prompt.strip() if negative_prompt and negative_prompt.strip() else default_neg

    # Build LoRA lists for high-noise and low-noise passes
    high_loras: List[Dict[str, Any]] = []
    low_loras: List[Dict[str, Any]] = []
    if use_lightning:
        high_loras.append({"name": m["lightning_high_lora"], "strength": 1.0})
        low_loras.append({"name": m["lightning_low_lora"], "strength": 1.0})

    for item in loras or []:
        target = (item.get("target") or "both").lower()
        if target in ("high", "both"):
            high_loras.append(item)
        if target in ("low", "both"):
            low_loras.append(item)

    wf: Dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": m["text_encoder"],
                "type": "wan",
                "device": "default",
            },
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": m["vae"],
            },
        },
        "3": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": m["high_noise_unet"],
                "weight_dtype": "default",
            },
        },
        "4": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": m["low_noise_unet"],
                "weight_dtype": "default",
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": positive_prompt,
                "clip": ["1", 0],
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": neg_text,
                "clip": ["1", 0],
            },
        },
        "7": {
            "class_type": "LoadImage",
            "inputs": {
                "image": start_image,
            },
        },
    }

    # Attach LoRA chains (IDs starting at 100)
    high_ref, next_id = _attach_lora_chain(wf, 100, ["3", 0], high_loras)
    low_ref, next_id = _attach_lora_chain(wf, next_id, ["4", 0], low_loras)

    # ModelSamplingSD3 shift
    wf["10"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {
            "shift": float(shift),
            "model": high_ref,
        },
    }
    wf["11"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {
            "shift": float(shift),
            "model": low_ref,
        },
    }

    # Route single-image I2V vs First-Last-Frame FLF2V
    if end_image:
        wf["8"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": end_image,
            },
        }
        wf["12"] = {
            "class_type": "WanFirstLastFrameToVideo",
            "inputs": {
                "positive": ["5", 0],
                "negative": ["6", 0],
                "vae": ["2", 0],
                "start_image": ["7", 0],
                "end_image": ["8", 0],
                "width": int(width),
                "height": int(height),
                "length": int(length),
                "batch_size": 1,
            },
        }
    else:
        wf["12"] = {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["5", 0],
                "negative": ["6", 0],
                "vae": ["2", 0],
                "start_image": ["7", 0],
                "width": int(width),
                "height": int(height),
                "length": int(length),
                "batch_size": 1,
            },
        }

    # Dual-stage MoE sampling: High Noise -> Low Noise
    wf["13"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "add_noise": "enable",
            "noise_seed": actual_seed,
            "steps": total_steps,
            "cfg": actual_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
            "model": ["10", 0],
            "positive": ["12", 0],
            "negative": ["12", 1],
            "latent_image": ["12", 2],
        },
    }
    wf["14"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "add_noise": "disable",
            "noise_seed": actual_seed,
            "steps": total_steps,
            "cfg": actual_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
            "model": ["11", 0],
            "positive": ["12", 0],
            "negative": ["12", 1],
            "latent_image": ["13", 0],
        },
    }

    # Decode & Native Video Save
    wf["15"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["14", 0],
            "vae": ["2", 0],
        },
    }
    wf["16"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": ["15", 0],
            "fps": float(fps),
        },
    }
    wf["17"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["16", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }

    return wf


def build_qwen_t2i_workflow(
    positive_prompt: str,
    negative_prompt: str = "",
    width: int = 896,
    height: int = 1152,
    use_lightning: bool = True,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 3.1,
    seed: Optional[int] = None,
    batch_size: int = 1,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "qwen/Qwen_T2I",
) -> Dict[str, Any]:
    """
    Build native ComfyUI API workflow for Qwen-Image FP8 Text-to-Image.
    Uses official ComfyUI native nodes:
      - UNETLoader, CLIPLoader (type="qwen_image"), VAELoader
      - ModelSamplingAuraFlow, EmptySD3LatentImage, KSampler, VAEDecode, SaveImage
    """
    m = {**DEFAULT_QWEN_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    total_steps = int(steps) if steps else (4 if use_lightning else 24)
    actual_cfg = float(cfg) if cfg is not None else (1.0 if use_lightning else 4.0)

    active_loras: List[Dict[str, Any]] = []
    if use_lightning:
        lora_name = m["lightning_lora"]
        # Auto-fallback between bf16 and fp32 variants if only one exists in local/Drive loras/
        try:
            from .config import MODELS_DIR
            loras_dir = (MODELS_DIR / "loras").resolve()
            if loras_dir.is_dir() and not (loras_dir / lora_name).is_file():
                alt = lora_name.replace("-bf16.", "-fp32.") if "-bf16." in lora_name else lora_name.replace("-fp32.", "-bf16.")
                if (loras_dir / alt).is_file():
                    lora_name = alt
        except Exception:
            pass
        active_loras.append({"name": lora_name, "strength": 1.0})
    active_loras.extend(loras or [])

    wf: Dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": m["text_encoder"],
                "type": "qwen_image",
                "device": "default",
            },
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": m["vae"],
            },
        },
        "3": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": m["unet"],
                "weight_dtype": "default",
            },
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": positive_prompt,
                "clip": ["1", 0],
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt.strip() if negative_prompt else "",
                "clip": ["1", 0],
            },
        },
        "6": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {
                "width": int(width),
                "height": int(height),
                "batch_size": max(1, min(4, int(batch_size))),
            },
        },
    }

    model_ref, _ = _attach_lora_chain(wf, 100, ["3", 0], active_loras)

    wf["10"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {
            "shift": float(shift),
            "model": model_ref,
        },
    }
    wf["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": actual_seed,
            "steps": total_steps,
            "cfg": actual_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["10", 0],
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
        },
    }
    wf["12"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["11", 0],
            "vae": ["2", 0],
        },
    }
    wf["13"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["12", 0],
            "filename_prefix": filename_prefix,
        },
    }

    return wf


def build_qwen_edit_workflow(
    image1: str,
    positive_prompt: str,
    image2: Optional[str] = None,
    image3: Optional[str] = None,
    negative_prompt: str = "",
    width: int = 896,
    height: int = 1152,
    use_lightning: bool = True,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 3.0,
    seed: Optional[int] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "qwen_edit/Qwen_Edit",
    preserve_makeup: bool = False,
    makeup_ref_slot: Optional[int] = None,
    makeup_prompt: str = "",
) -> Dict[str, Any]:
    """
    Build native ComfyUI API workflow for Qwen-Image-Edit-2509 (multi-image character/outfit fusion & 3-view).
    Uses official ComfyUI native nodes:
      - UNETLoader, CLIPLoader (type="qwen_image"), VAELoader, LoadImage (1..3)
      - LoraLoaderModelOnly, ModelSamplingAuraFlow, CFGNorm
      - TextEncodeQwenImageEditPlus, EmptySD3LatentImage, KSampler, VAEDecode, SaveImage
    When preserve_makeup=True, chains a 2nd native Qwen-Image-Edit pass (without BFS/identity LoRAs)
    that transfers exact eye/lip/blush/mole makeup from the face reference onto Pass 1's output while
    strictly preserving Pass 1's hairstyle, head-to-body ratio, full-body framing, outfit, and background.
    """
    m = {**DEFAULT_QWEN_EDIT_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    total_steps = int(steps) if steps else (4 if use_lightning else 20)
    actual_cfg = float(cfg) if cfg is not None else (1.0 if use_lightning else 4.0)

    lightning_name: Optional[str] = None
    active_loras: List[Dict[str, Any]] = []
    if use_lightning:
        lora_name = m["lightning_lora"]
        # Auto-fallback between bf16 and fp32 variants if only one exists in local/Drive loras/
        try:
            from .config import MODELS_DIR
            loras_dir = (MODELS_DIR / "loras").resolve()
            if loras_dir.is_dir() and not (loras_dir / lora_name).is_file():
                alt = lora_name.replace("-bf16.", "-fp32.") if "-bf16." in lora_name else lora_name.replace("-fp32.", "-bf16.")
                if (loras_dir / alt).is_file():
                    lora_name = alt
        except Exception:
            pass
        lightning_name = lora_name
        active_loras.append({"name": lora_name, "strength": 1.0})
    active_loras.extend(loras or [])

    wf: Dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": m["text_encoder"], "type": "qwen_image", "device": "default"},
        },
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image1}},
    }
    enc_imgs: Dict[str, Any] = {"image1": ["4", 0]}
    if image2:
        wf["5"] = {"class_type": "LoadImage", "inputs": {"image": image2}}
        enc_imgs["image2"] = ["5", 0]
    if image3:
        wf["6"] = {"class_type": "LoadImage", "inputs": {"image": image3}}
        enc_imgs["image3"] = ["6", 0]

    model_ref, _ = _attach_lora_chain(wf, 100, ["3", 0], active_loras)
    wf["10"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": float(shift), "model": model_ref}}
    wf["11"] = {"class_type": "CFGNorm", "inputs": {"strength": 1.0, "model": ["10", 0]}}
    wf["12"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {"clip": ["1", 0], "vae": ["2", 0], "prompt": positive_prompt, **enc_imgs},
    }
    wf["13"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {"clip": ["1", 0], "vae": ["2", 0], "prompt": negative_prompt.strip() if negative_prompt else "", **enc_imgs},
    }
    wf["14"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
    }
    wf["15"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": actual_seed,
            "steps": total_steps,
            "cfg": actual_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["11", 0],
            "positive": ["12", 0],
            "negative": ["13", 0],
            "latent_image": ["14", 0],
        },
    }
    wf["16"] = {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["2", 0]}}

    final_img_ref = ["16", 0]
    if preserve_makeup:
        # Determine which uploaded image holds the reference face/makeup
        slot = makeup_ref_slot
        if slot not in (1, 2, 3):
            uses_head_swap = any("bfs_head" in (it.get("name") or "").lower() for it in (loras or []))
            slot = 2 if (uses_head_swap and image2) else 1
        if slot == 3 and image3:
            ref_node = ["6", 0]
        elif slot == 2 and image2:
            ref_node = ["5", 0]
        else:
            ref_node = ["4", 0]

        # Pass 2 uses clean base model (+ only Lightning LoRA if enabled), dropping BFS LoRA so makeup isn't washed out
        pass2_model_ref: List[Any] = ["3", 0]
        if lightning_name:
            wf["200"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": lightning_name, "strength_model": 1.0, "model": ["3", 0]},
            }
            pass2_model_ref = ["200", 0]

        base_makeup_prompt = (
            "Apply ONLY the exact eye makeup, eyeshadow depth, crisp eyeliner, curled eyelashes, iris color and eye details, "
            "eyebrow shape, any beauty marks or moles, subtle 3D nose-bridge and cheekbone contouring, and natural lip color "
            "from picture 2 onto the person's face in picture 1. "
            "Do NOT add extra blush or over-whiten or flatten the skin; strictly preserve sharp 3D facial sculpting, "
            "realistic studio shadow depth on the nose, cheeks and jawline, and natural skin texture. "
            "Keep the EXACT same full-body framing, camera distance, pose, hairstyle, head size, head-to-body proportion, "
            "clothing, accessories, lighting, and background from picture 1 with zero zooming, cropping, or layout changes."
        )
        extra_makeup = (makeup_prompt or "").strip()
        final_makeup_prompt = (
            f"{base_makeup_prompt} Additional makeup emphasis: {extra_makeup}"
            if extra_makeup
            else base_makeup_prompt
        )
        makeup_neg = (
            (negative_prompt.strip() + ", " if negative_prompt and negative_prompt.strip() else "")
            + "heavy blush, pink cheeks, flat face, overexposed skin, washed out shadows"
        )
        wf["21"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": float(shift), "model": pass2_model_ref}}
        wf["22"] = {"class_type": "CFGNorm", "inputs": {"strength": 1.0, "model": ["21", 0]}}
        wf["23"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": final_makeup_prompt,
                "image1": ["16", 0],
                "image2": ref_node,
            },
        }
        wf["24"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": makeup_neg,
                "image1": ["16", 0],
                "image2": ref_node,
            },
        }
        wf["25"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        }
        wf["26"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": actual_seed + 1,
                "steps": total_steps,
                "cfg": actual_cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["22", 0],
                "positive": ["23", 0],
                "negative": ["24", 0],
                "latent_image": ["25", 0],
            },
        }
        wf["27"] = {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["2", 0]}}
        final_img_ref = ["27", 0]

    wf["17"] = {"class_type": "SaveImage", "inputs": {"images": final_img_ref, "filename_prefix": filename_prefix}}
    return wf


def _compute_animate_chunks(total_frames: int, max_chunk: int = 77, overlap: int = 5) -> List[int]:
    """Compute WanAnimateToVideo chunk lengths (each 4k+1, <= max_chunk) to cover total_frames."""
    target = max(17, int(total_frames))
    if target <= max_chunk:
        return [max(17, ((target - 1 + 3) // 4) * 4 + 1)]
    chunks = [max_chunk]
    covered = max_chunk
    step = max_chunk - overlap
    while covered < target:
        rem = target - covered
        if rem >= step:
            chunks.append(max_chunk)
            covered += step
        else:
            raw_len = rem + overlap
            aligned = max(17, ((raw_len - 1 + 3) // 4) * 4 + 1)
            aligned = min(max_chunk, aligned)
            chunks.append(aligned)
            covered += aligned - overlap
    return chunks


def build_wan22_animate_workflow(
    reference_image: str,
    driving_video: str,
    positive_prompt: str = "",
    negative_prompt: str = "",
    width: int = 480,
    height: int = 832,
    length: int = 77,
    fps: int = 16,
    use_lightning: bool = True,
    use_relight: bool = False,
    keep_audio: bool = True,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 8.0,
    seed: Optional[int] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "wan22_animate/Wan22_Animate",
    source_frame_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build official ComfyUI native API workflow for Wan 2.2 Animate 14B (Move / Dance Motion Transfer).
    Uses official ComfyUI native nodes + comfyui_controlnet_aux DWPreprocessor:
      - UNETLoader, CLIPLoader (wan), VAELoader, CLIPVisionLoader, CLIPVisionEncode
      - LoadImage (reference_image), LoadVideo (driving_video) -> GetVideoComponents -> ImageScale(w, h) -> DWPreprocessor
      - Omits face_video by default (avoids waist-crop & back-view corruption; verified optional in model_animate.py)
      - Automatically chains multi-chunk WanAnimateToVideo (continue_motion + video_frame_offset + ImageFromBatch + BatchImagesNode)
        whenever requested length > 77 frames (e.g. 8.5s = 136 frames -> 2 chunks)
      - Trims audio via TrimAudioDuration to exact output video duration so audio stays in sync
    """
    m = {**DEFAULT_WAN_ANIMATE_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    total_steps = int(steps) if steps else (6 if use_lightning else 20)
    actual_cfg = float(cfg) if cfg is not None else (1.0 if use_lightning else 4.0)

    pos_text = (positive_prompt or "").strip() or "a stylish character dancing smoothly with natural fluid motion, high quality, sharp details"
    default_neg = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
        "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
        "杂乱的背景，三条腿，背景人很多，倒着走"
    )
    neg_text = negative_prompt.strip() if negative_prompt and negative_prompt.strip() else default_neg

    # WanAnimateToVideo requires width/height multiples of 16; cap max length to 221 frames (~13.8s @ 16fps)
    w = max(256, int(width) // 16 * 16)
    h = max(256, int(height) // 16 * 16)
    req_len = int(length or 0)
    if req_len <= 0:
        target_frames = min(221, max(17, int(source_frame_count or 77)))
    else:
        target_frames = min(221, max(17, req_len))
        if source_frame_count and source_frame_count >= 17:
            target_frames = min(target_frames, int(source_frame_count))

    overlap = 5
    chunk_lengths = _compute_animate_chunks(target_frames, max_chunk=77, overlap=overlap)

    active_loras: List[Dict[str, Any]] = []
    if use_lightning:
        active_loras.append({"name": m["lightning_lora"], "strength": 1.0})
    if use_relight:
        active_loras.append({"name": m["relight_lora"], "strength": 1.0})
    active_loras.extend(loras or [])

    wf: Dict[str, Any] = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["text_encoder"], "type": "wan", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "4": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": m["clip_vision"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": pos_text, "clip": ["1", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["1", 0]}},
        "7": {"class_type": "LoadImage", "inputs": {"image": reference_image}},
        "8": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["4", 0], "image": ["7", 0], "crop": "none"}},
        "9": {"class_type": "LoadVideo", "inputs": {"file": driving_video}},
        "10": {"class_type": "GetVideoComponents", "inputs": {"video": ["9", 0]}},
        # Pre-scale driving frames to target (w, h) before DWPreprocessor for faster pose extraction & aspect alignment
        "11": {
            "class_type": "ImageScale",
            "inputs": {
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "center",
                "image": ["10", 0],
            },
        },
        "12": {
            "class_type": "DWPreprocessor",
            "inputs": {
                "detect_hand": "enable",
                "detect_body": "enable",
                "detect_face": "enable",
                "resolution": max(w, h),
                "bbox_detector": "yolox_l.onnx",
                "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
                "scale_stick_for_xinsr_cn": "disable",
                "image": ["11", 0],
            },
        },
    }

    model_ref, nid = _attach_lora_chain(wf, 100, ["3", 0], active_loras)
    wf["13"] = {"class_type": "ModelSamplingSD3", "inputs": {"shift": float(shift), "model": model_ref}}

    nid = max(nid, 200)
    prev_images_ref: Optional[List[Any]] = None
    prev_offset_ref: Any = 0
    total_generated = 0

    for idx, chunk_len in enumerate(chunk_lengths):
        wan_id = str(nid); nid += 1
        samp_id = str(nid); nid += 1
        trim_id = str(nid); nid += 1
        dec_id = str(nid); nid += 1

        wan_inputs: Dict[str, Any] = {
            "positive": ["5", 0],
            "negative": ["6", 0],
            "vae": ["2", 0],
            "width": w,
            "height": h,
            "length": chunk_len,
            "batch_size": 1,
            "continue_motion_max_frames": overlap,
            "video_frame_offset": prev_offset_ref,
            "clip_vision_output": ["8", 0],
            "reference_image": ["7", 0],
            "pose_video": ["12", 0],
        }
        if prev_images_ref is not None:
            wan_inputs["continue_motion"] = prev_images_ref

        wf[wan_id] = {"class_type": "WanAnimateToVideo", "inputs": wan_inputs}
        wf[samp_id] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": actual_seed,
                "steps": total_steps,
                "cfg": actual_cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["13", 0],
                "positive": [wan_id, 0],
                "negative": [wan_id, 1],
                "latent_image": [wan_id, 2],
            },
        }
        wf[trim_id] = {
            "class_type": "TrimVideoLatent",
            "inputs": {
                "samples": [samp_id, 0],
                "trim_amount": [wan_id, 3],
            },
        }
        wf[dec_id] = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": [trim_id, 0],
                "vae": ["2", 0],
            },
        }

        if prev_images_ref is None:
            prev_images_ref = [dec_id, 0]
            total_generated = chunk_len
        else:
            slice_id = str(nid); nid += 1
            batch_id = str(nid); nid += 1
            wf[slice_id] = {
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": [dec_id, 0],
                    "batch_index": [wan_id, 4],
                    "length": 4096,
                },
            }
            wf[batch_id] = {
                "class_type": "BatchImagesNode",
                "inputs": {
                    "images.image0": prev_images_ref,
                    "images.image1": [slice_id, 0],
                },
            }
            prev_images_ref = [batch_id, 0]
            total_generated += chunk_len - overlap

        prev_offset_ref = [wan_id, 5]

    final_frames = total_generated
    if target_frames < total_generated:
        cap_id = str(nid); nid += 1
        wf[cap_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {
                "image": prev_images_ref,
                "batch_index": 0,
                "length": target_frames,
            },
        }
        prev_images_ref = [cap_id, 0]
        final_frames = target_frames

    create_inputs: Dict[str, Any] = {"images": prev_images_ref, "fps": float(fps)}
    if keep_audio:
        atrim_id = str(nid); nid += 1
        wf[atrim_id] = {
            "class_type": "TrimAudioDuration",
            "inputs": {
                "audio": ["10", 1],
                "start_index": 0.0,
                "duration": round(final_frames / float(fps), 3),
            },
        }
        create_inputs["audio"] = [atrim_id, 0]

    wf["18"] = {"class_type": "CreateVideo", "inputs": create_inputs}
    wf["19"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["18", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return wf
