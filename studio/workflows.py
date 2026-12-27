"""Official native ComfyUI API workflow builders for Wan 2.2 I2V / FLF2V and Qwen-Image T2I."""
import random
from typing import Any, Dict, List, Optional

from .config import (
    DEFAULT_MINIMAX_H3_MODELS,
    DEFAULT_QWEN_EDIT_MODELS,
    DEFAULT_QWEN_MODELS,
    DEFAULT_SCAIL2_MODELS,
    DEFAULT_WAN_ANIMATE_MODELS,
    DEFAULT_WAN_MODELS,
    MODELS_DIR,
)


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
    auto_face_lock: bool = False,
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
    Optional chained refinement passes inside the same graph (reusing VRAM-resident UNET/CLIP/VAE):
      - auto_face_lock=True: chains a BFS Face V1 face-only identity-lock pass (image1=face ref, image2=Pass 1 outfit output)
        so "人物换装融合" delivers outfit swap + exact face alignment in one click (auto-skipped if Pass 1 already runs BFS).
      - preserve_makeup=True: chains a clean native Qwen-Image-Edit 3D makeup restoration pass (without BFS LoRA)
        transferring exact eye/lip/mole/3D contour makeup from the face reference onto the locked face.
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

    # Determine which uploaded image holds the reference face/makeup (shared by auto_face_lock & preserve_makeup)
    already_uses_bfs = any(
        ("bfs_face" in (it.get("name") or "").lower() or "bfs_head" in (it.get("name") or "").lower())
        for it in (loras or [])
    )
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

    # Optional Pass 1.5: Automatic BFS Face V1 face-only identity lock after outfit fusion
    if auto_face_lock and not already_uses_bfs:
        bfs_model_ref: List[Any] = ["3", 0]
        if lightning_name:
            wf["180"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": lightning_name, "strength_model": 1.0, "model": ["3", 0]},
            }
            bfs_model_ref = ["180", 0]
        wf["181"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": m.get("bfs_face_lora", "bfs_face_v1_qwen_image_edit_2509.safetensors"),
                "strength_model": 1.0,
                "model": bfs_model_ref,
            },
        }
        bfs_face_prompt = (
            "Face swap: accurately transfer ONLY the exact facial features, eyes, eyebrows, nose, lips, and facial identity "
            "from the person in picture 1 onto the person in picture 2. "
            "Strictly preserve picture 2's exact full-body framing, camera distance, head size, head-to-body proportion, "
            "hairstyle, outfit, accessories, pose, lighting, and background with zero changes to hair or clothing."
        )
        wf["182"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": float(shift), "model": ["181", 0]}}
        wf["183"] = {"class_type": "CFGNorm", "inputs": {"strength": 1.0, "model": ["182", 0]}}
        wf["184"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": bfs_face_prompt,
                "image1": ref_node,
                "image2": final_img_ref,
            },
        }
        wf["185"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": negative_prompt.strip() if negative_prompt else "",
                "image1": ref_node,
                "image2": final_img_ref,
            },
        }
        wf["186"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        }
        wf["187"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": actual_seed + 1,
                "steps": total_steps,
                "cfg": actual_cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["183", 0],
                "positive": ["184", 0],
                "negative": ["185", 0],
                "latent_image": ["186", 0],
            },
        }
        wf["188"] = {"class_type": "VAEDecode", "inputs": {"samples": ["187", 0], "vae": ["2", 0]}}
        final_img_ref = ["188", 0]

    if preserve_makeup:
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
                "image1": final_img_ref,
                "image2": ref_node,
            },
        }
        wf["24"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": makeup_neg,
                "image1": final_img_ref,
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
                "seed": actual_seed + 2,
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


def build_scail2_workflow(
    reference_image: str,
    driving_video: str,
    positive_prompt: str = "",
    negative_prompt: str = "",
    width: int = 576,
    height: int = 1024,
    length: int = 81,
    fps: int = 16,
    quality_preset: str = "sweetspot",  # "fast" (6-step L0.8) | "sweetspot" (10-step L0.8, default) | "hq" (24-step non-distill)
    replacement_mode: bool = True,
    keep_audio: bool = True,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 5.0,
    seed: Optional[int] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "scail2/SCAIL2_Dance",
    source_frame_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build official ComfyUI native API workflow for SCAIL-2 14B (2026 next-gen motion transfer & real-room replacement).
    Uses ComfyUI 0.50+ native nodes (zero custom nodes required):
      - UNETLoader (SCAIL-2 FP8), LoraLoaderModelOnly (DPO + optional LightX2V 0.8), ModelSamplingSD3
      - CheckpointLoaderSimple (SAM 3.1) -> SAM3_VideoTrack (driving + ref) -> SCAIL2ColoredMask
      - WanSCAILToVideo with automatic multi-chunk continuation (previous_frames + video_frame_offset + overlap=5)
      - SamplerCustom + VAEDecode + TrimAudioDuration + CreateVideo + SaveVideo
    """
    m = {**DEFAULT_SCAIL2_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    preset = (quality_preset or "sweetspot").strip().lower()
    if preset not in ("fast", "sweetspot", "hq"):
        preset = "sweetspot"

    use_lightx2v = preset in ("fast", "sweetspot")
    default_steps = 6 if preset == "fast" else (10 if preset == "sweetspot" else 24)
    default_cfg = 1.0 if use_lightx2v else 4.5
    total_steps = int(steps) if steps else default_steps
    actual_cfg = float(cfg) if cfg is not None else default_cfg

    pos_text = (positive_prompt or "").strip() or (
        "A realistic, sharp high-definition smartphone video of the person in the reference image dancing smoothly "
        "and naturally with exact beat synchronization, crisp anatomically accurate fingers, natural hands, "
        "realistic fabric movement, sharp focus, authentic indoor lighting, and natural floor shadows."
    )
    default_neg = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，模糊的手指，"
        "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，穿模，重影"
    )
    neg_text = negative_prompt.strip() if negative_prompt and negative_prompt.strip() else default_neg

    w = max(256, int(width) // 16 * 16)
    h = max(256, int(height) // 16 * 16)
    max_chunk = 81
    overlap = 5

    req_len = int(length or 0)
    if req_len <= 0:
        target_frames = min(233, max(21, int(source_frame_count or max_chunk)))
    else:
        target_frames = min(233, max(21, req_len))
        if source_frame_count and source_frame_count >= 21:
            target_frames = min(target_frames, int(source_frame_count))

    chunk_lengths = _compute_animate_chunks(target_frames, max_chunk=max_chunk, overlap=overlap)
    # Total frames required from driving video to cover all chunks
    covered_frames = chunk_lengths[0] + sum(c - overlap for c in chunk_lengths[1:])

    active_loras: List[Dict[str, Any]] = [{"name": m["dpo_lora"], "strength": 1.0}]
    if use_lightx2v:
        active_loras.append({"name": m["lightning_lora"], "strength": 0.8})
    active_loras.extend(loras or [])

    wf: Dict[str, Any] = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["text_encoder"], "type": "wan", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "6": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": m["clip_vision"]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": pos_text, "clip": ["1", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["1", 0]}},
        "10": {"class_type": "LoadImage", "inputs": {"image": reference_image}},
        "11": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["6", 0], "image": ["10", 0], "crop": "none"}},
        "12": {"class_type": "LoadVideo", "inputs": {"file": driving_video}},
        "13": {"class_type": "GetVideoComponents", "inputs": {"video": ["12", 0]}},
        "14": {"class_type": "ImageFromBatch", "inputs": {"image": ["13", 0], "batch_index": 0, "length": covered_frames}},
        "15": {"class_type": "ImageScale", "inputs": {"upscale_method": "area", "width": w, "height": h, "crop": "center", "image": ["14", 0]}},
        "20": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": m["sam3_ckpt"]}},
        "21": {"class_type": "CLIPTextEncode", "inputs": {"text": "human", "clip": ["20", 1]}},
        "22": {
            "class_type": "SAM3_VideoTrack",
            "inputs": {"images": ["15", 0], "model": ["20", 0], "conditioning": ["21", 0], "detection_threshold": 0.5, "max_objects": 1, "detect_interval": 1},
        },
        "23": {
            "class_type": "SAM3_VideoTrack",
            "inputs": {"images": ["10", 0], "model": ["20", 0], "conditioning": ["21", 0], "detection_threshold": 0.5, "max_objects": 1, "detect_interval": 1},
        },
        "24": {
            "class_type": "SCAIL2ColoredMask",
            "inputs": {
                "driving_track_data": ["22", 0],
                "ref_track_data": ["23", 0],
                "object_indices": "",
                "sort_by": "area",
                "replacement_mode": bool(replacement_mode),
            },
        },
    }

    model_ref, nid = _attach_lora_chain(wf, 100, ["3", 0], active_loras)
    wf["5"] = {"class_type": "ModelSamplingSD3", "inputs": {"shift": float(shift), "model": model_ref}}
    wf["31"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    wf["32"] = {"class_type": "BasicScheduler", "inputs": {"model": ["5", 0], "scheduler": "simple", "steps": total_steps, "denoise": 1.0}}

    nid = max(nid, 200)
    acc_images_ref: Optional[List[Any]] = None
    last_decoded_ref: Optional[List[Any]] = None
    frame_offset = 0

    for idx, chunk_len in enumerate(chunk_lengths):
        scail_id = str(nid); nid += 1
        samp_id = str(nid); nid += 1
        dec_id = str(nid); nid += 1

        scail_inputs: Dict[str, Any] = {
            "positive": ["7", 0],
            "negative": ["8", 0],
            "vae": ["2", 0],
            "width": w,
            "height": h,
            "length": chunk_len,
            "batch_size": 1,
            "pose_strength": 1.0,
            "pose_start": 0.0,
            "pose_end": 1.0,
            "video_frame_offset": frame_offset,
            "previous_frame_count": overlap,
            "pose_video": ["15", 0],
            "pose_video_mask": ["24", 0],
            "replacement_mode": bool(replacement_mode),
            "reference_image": ["10", 0],
            "reference_image_mask": ["24", 1],
            "clip_vision_output": ["11", 0],
        }
        if last_decoded_ref is not None:
            scail_inputs["previous_frames"] = last_decoded_ref

        wf[scail_id] = {"class_type": "WanSCAILToVideo", "inputs": scail_inputs}
        wf[samp_id] = {
            "class_type": "SamplerCustom",
            "inputs": {
                "model": ["5", 0],
                "add_noise": True,
                "noise_seed": actual_seed + idx,
                "cfg": actual_cfg,
                "positive": [scail_id, 0],
                "negative": [scail_id, 1],
                "sampler": ["31", 0],
                "sigmas": ["32", 0],
                "latent_image": [scail_id, 2],
            },
        }
        wf[dec_id] = {"class_type": "VAEDecode", "inputs": {"samples": [samp_id, 1], "vae": ["2", 0]}}
        last_decoded_ref = [dec_id, 0]

        if acc_images_ref is None:
            acc_images_ref = [dec_id, 0]
            frame_offset = chunk_len - overlap
        else:
            slice_id = str(nid); nid += 1
            concat_id = str(nid); nid += 1
            wf[slice_id] = {
                "class_type": "ImageFromBatch",
                "inputs": {"image": [dec_id, 0], "batch_index": overlap, "length": chunk_len - overlap},
            }
            wf[concat_id] = {
                "class_type": "ImageBatch",
                "inputs": {"image1": acc_images_ref, "image2": [slice_id, 0]},
            }
            acc_images_ref = [concat_id, 0]
            frame_offset += chunk_len - overlap

    final_frames = covered_frames
    if target_frames < covered_frames:
        cap_id = str(nid); nid += 1
        wf[cap_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": acc_images_ref, "batch_index": 0, "length": target_frames},
        }
        acc_images_ref = [cap_id, 0]
        final_frames = target_frames

    create_inputs: Dict[str, Any] = {"images": acc_images_ref, "fps": float(fps)}
    if keep_audio:
        atrim_id = str(nid); nid += 1
        wf[atrim_id] = {
            "class_type": "TrimAudioDuration",
            "inputs": {"audio": ["13", 1], "start_index": 0.0, "duration": round(final_frames / float(fps), 3)},
        }
        create_inputs["audio"] = [atrim_id, 0]

    wf["36"] = {"class_type": "CreateVideo", "inputs": create_inputs}
    wf["37"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["36", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"},
    }
    return wf


def build_minimax_h3_ref2va_workflow(
    reference_image: str,
    driving_video: str,
    positive_prompt: str = "",
    width: int = 576,
    height: int = 1024,
    length: int = 124,
    use_turbo: bool = True,
    steps: Optional[int] = None,
    shift_video: float = 6.0,
    shift_audio: float = 3.0,
    keep_original_audio: bool = True,
    use_context_windows: Optional[bool] = None,
    seed: Optional[int] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    models: Optional[Dict[str, str]] = None,
    filename_prefix: str = "minimax_h3/MiniMax_H3_Ref2VA",
    extra_reference_images: Optional[List[str]] = None,
    mode: str = "character_swap",
    use_charswap_lora: bool = False,
) -> Dict[str, Any]:
    """
    Build official ComfyUI native API workflow for MiniMax-H3 Ref2VA (Reference-to-Video-Audio, 24fps).
    Supports:
      - LightX2V 8-step v1.1 768p Turbo LoRA (+ optional akatz-ai Character-Swap v1.5 LoRA)
      - Auto MiniMaxH3ContextWindows for long clips (>158 frames / >6.5s)
      - mode="character_swap": seamless full-person dance choreography replacement via <Picture 1> + <Video 1>
      - mode="outfit_tryon": multi-view (up to 9 reference images: front/side/back) garment-only virtual try-on
        that strictly preserves the real dancer's face, hair, body proportions, stockings/shoes, and room
    """
    m = {**DEFAULT_MINIMAX_H3_MODELS, **(models or {})}
    actual_seed = _normalize_seed(seed)
    total_steps = int(steps) if steps else (8 if use_turbo else 20)

    # MiniMax-H3 dimensions must be multiples of 32; length snaps to 17k + 5 at 24fps (124 ~= 5.17s, 226 ~= 9.42s)
    w = max(256, int(width) // 32 * 32)
    h = max(256, int(height) // 32 * 32)
    raw_len = max(22, min(362, int(length or 124)))
    snapped_len = 5 + ((raw_len - 5 + 16) // 17) * 17
    dur_sec = round(snapped_len / 24.0, 3)

    all_ref_imgs = [reference_image] + [
        img.strip() for img in (extra_reference_images or []) if isinstance(img, str) and img.strip()
    ]
    all_ref_imgs = all_ref_imgs[:9]  # MiniMaxH3ReferenceToVideo supports up to 9 ref images

    actual_mode = (mode or "character_swap").strip().lower()
    extra_desc = (positive_prompt or "").strip()

    if actual_mode == "outfit_tryon":
        pic_refs = ", ".join(f"<Picture {i + 1}>" for i in range(len(all_ref_imgs)))
        view_hint = (
            " (<Picture 1> shows the front view, <Picture 2> shows the side view, and <Picture 3> shows the back view)"
            if len(all_ref_imgs) >= 3
            else (" (<Picture 1> shows the front view and <Picture 2> shows the alternate angle)" if len(all_ref_imgs) == 2 else "")
        )
        prompt_text = (
            "subject_definitions:\n"
            f"<Outfit 1> is ONLY the clothing/garment design shown across {pic_refs}{view_hint}. "
            "Replicate every fabric color, cut, collar, piping, button, badge, pattern, and hem detail of <Outfit 1> faithfully "
            "from every angle as the person moves or turns.\n"
            "<Subject 1> is the EXACT SAME real person from <Video 1> — STRICTLY preserve their exact original face, facial structure, "
            "makeup, expression, hairstyle, skin tone, body proportions, limbs, original stockings/footwear, and personal identity.\n\n"
            "integrated_multimodal_description:\n"
            "[Shot 1] A realistic, sharp video strictly preserving the exact scene, environment, camera framing, camera motion, lighting, "
            "timing, posture, and every body movement of <Video 1> without inventing any extra motion. "
            "Keep <Subject 1>'s exact face, hair, body proportions, limbs, footwear, and every action completely unchanged from <Video 1>; "
            "ONLY replace the corresponding clothing with <Outfit 1> fitted naturally onto their body with realistic cloth draping, "
            "crisp pattern continuity, anatomically accurate hands and fingers, and natural lighting and shadows matching <Video 1>."
            + (f" {extra_desc}" if extra_desc else "")
            + "\n\noverall_soundscape:\nPreserve the exact original audio and timing of <Video 1>."
        )
    else:
        pic_refs = " and ".join(f"<Picture {i + 1}>" for i in range(len(all_ref_imgs)))
        prompt_text = (
            "subject_definitions:\n"
            f"<Subject 1> is the person in {pic_refs}, preserving their exact face, makeup, hairstyle, outfit, accessories, and body proportions.\n\n"
            "integrated_multimodal_description:\n"
            "[Shot 1] A realistic, sharp video strictly preserving the exact scene, environment, camera framing, camera motion, lighting, "
            "timing, posture, and every movement of <Video 1> without inventing any extra motion. "
            "Replace the person in <Video 1> completely with <Subject 1>. "
            "<Subject 1> faithfully mirrors every exact head movement, facial expression, body posture, gait, and hand gesture from <Video 1> "
            "with anatomically accurate fingers, natural physics, realistic fabric movement, and natural shadows matching <Video 1>."
            + (f" {extra_desc}" if extra_desc else "")
            + "\n\noverall_soundscape:\nPreserve the exact original audio and timing of <Video 1>."
        )

    active_loras: List[Dict[str, Any]] = []
    if use_turbo:
        active_loras.append({"name": m["turbo_lora"], "strength": 1.0})
    if use_charswap_lora and actual_mode != "outfit_tryon":
        cswap_name = m.get("charswap_lora", "h3_character_swap_v1.5.safetensors")
        already_in = any((it.get("name") or "") == cswap_name for it in (loras or []))
        if not already_in and (MODELS_DIR / "loras" / cswap_name).is_file():
            active_loras.append({"name": cswap_name, "strength": 1.0})
    active_loras.extend(loras or [])

    wf: Dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["text_encoder"], "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": m["audio_vae"]}},
        "10": {"class_type": "LoadImage", "inputs": {"image": all_ref_imgs[0]}},
        "11": {"class_type": "LoadVideo", "inputs": {"file": driving_video}},
        "12": {"class_type": "GetVideoComponents", "inputs": {"video": ["11", 0]}},
        "13": {"class_type": "ImageFromBatch", "inputs": {"image": ["12", 0], "batch_index": 0, "length": snapped_len}},
        "14": {"class_type": "ImageScale", "inputs": {"image": ["13", 0], "upscale_method": "area", "width": w, "height": h, "crop": "center"}},
        "15": {"class_type": "TrimAudioDuration", "inputs": {"audio": ["12", 1], "start_index": 0.0, "duration": dur_sec}},
    }

    ref_img_inputs: Dict[str, Any] = {"ref_images.ref_image_0": ["10", 0]}
    for idx, extra_img in enumerate(all_ref_imgs[1:], start=1):
        node_id = str(40 + idx)
        wf[node_id] = {"class_type": "LoadImage", "inputs": {"image": extra_img}}
        ref_img_inputs[f"ref_images.ref_image_{idx}"] = [node_id, 0]

    model_ref, _ = _attach_lora_chain(wf, 100, ["1", 0], active_loras)
    wf["6"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {"model": model_ref, "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
    }
    sampling_model_ref: List[Any] = ["6", 0]
    enable_cw = use_context_windows if use_context_windows is not None else (snapped_len > 158)
    if enable_cw:
        wf["7"] = {
            "class_type": "MiniMaxH3ContextWindows",
            "inputs": {
                "model": ["6", 0],
                "context_length": 124,
                "context_overlap": 39,
                "fuse_method": "pyramid",
                "freenoise": True,
                "split_conds_to_windows": False,
                "sequential_steps": 0,
                "carry_frames": 5,
            },
        }
        sampling_model_ref = ["7", 0]

    wf["20"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": prompt_text,
            "width": w,
            "height": h,
            "length": snapped_len,
            "ref_image_size": "match",
            **ref_img_inputs,
            "ref_videos.ref_video_0": ["14", 0],
            "ref_video_audios.ref_video_audio_0": ["15", 0],
        },
    }
    wf["21"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": actual_seed}}
    wf["22"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": sampling_model_ref, "scheduler": "simple", "steps": total_steps, "denoise": 1.0}}
    wf["24"] = {"class_type": "BasicGuider", "inputs": {"model": sampling_model_ref, "conditioning": ["20", 0]}}
    wf["25"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["21", 0],
            "guider": ["24", 0],
            "sampler": ["22", 0],
            "sigmas": ["23", 0],
            "latent_image": ["20", 1],
        },
    }
    wf["30"] = {"class_type": "VAEDecode", "inputs": {"samples": ["25", 0], "vae": ["3", 0]}}
    if keep_original_audio:
        audio_ref = ["15", 0]
    else:
        wf["31"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["25", 0], "vae": ["4", 0]}}
        audio_ref = ["31", 0]
    wf["32"] = {"class_type": "CreateVideo", "inputs": {"images": ["30", 0], "audio": audio_ref, "fps": 24.0}}
    wf["33"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["32", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"},
    }
    return wf
