"""Civitai & HuggingFace LoRA URL inspector with automatic model compatibility checks."""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import CIVITAI_API_TOKEN, MODELS_DIR

META_FILE = ".wan_lora_meta.json"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) WanStudio/1.0"


def _http_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 15) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_role(filename: str, version_name: str = "") -> str:
    text = f"{filename} {version_name}".lower()
    is_high = bool(re.search(r"(^|[\W_])(high|hi|highnoise|high_noise|stage1)([\W_]|$)", text))
    is_low = bool(re.search(r"(^|[\W_])(low|lo|lownoise|low_noise|stage2)([\W_]|$)", text))
    if is_high and not is_low:
        return "high"
    if is_low and not is_high:
        return "low"
    return "single"


def classify_compatibility(
    base_model: str,
    target_model: str = "wan22_i2v",
    filename_hint: str = "",
) -> Tuple[str, str, str]:
    """Return (compat, detected_family, reason).

    compat: 'native' | 'partial' | 'incompatible'
    detected_family: 'wan22_i2v' | 'wan22_t2v' | 'wan21' | 'qwen_image' | 'other'
    """
    bm = (base_model or "").strip()
    bm_low = bm.lower()
    hint_low = (filename_hint or "").lower()
    combined = f"{bm_low} {hint_low}"

    # Identify model family from metadata + filename
    if "minimax" in combined or "hailuo" in combined or re.search(r"(^|[\W_])h3([\W_]|$)", combined):
        family = "minimax_h3"
    elif "qwen" in bm_low or ("qwen" in hint_low and "wan" not in combined):
        family = "qwen_image"
    elif "wan" in bm_low or "scail" in combined or "wan2.2" in hint_low or "wan22" in hint_low or "wan2.1" in hint_low or "wan21" in hint_low:
        if "2.2" in combined or "a14b" in combined or "wan22" in combined:
            if "5b" in combined:
                family = "wan22_5b"
            elif "t2v" in combined and "i2v" not in combined and "inp" not in combined:
                family = "wan22_t2v"
            else:
                family = "wan22_i2v"
        elif "2.1" in combined or "wan21" in combined or "scail" in combined or "14b" in bm_low:
            family = "wan21"
        else:
            family = "wan_other"
    else:
        family = "other"

    target = (target_model or "auto").lower()
    if target == "auto":
        if family == "wan22_i2v":
            return "native", family, f"原生适配 Wan 2.2 14B I2V（底模：{bm or 'Wan 2.2 I2V'}）"
        if family == "qwen_image":
            return "native", family, f"原生适配 Qwen-Image 文生图（底模：{bm or 'Qwen-Image'}）"
        if family == "minimax_h3":
            return "native", family, f"原生适配 MiniMax-H3（底模：{bm or 'MiniMax-H3'}）"
        if family in ("wan21", "wan22_t2v", "wan_other"):
            return "partial", family, f"同属 Wan 家族（{bm or family}），可在 SCAIL-2 / Wan 2.2 低噪阶段使用"
        return "incompatible", family, f"底模为「{bm or '未知架构'}」，与当前平台内置模型均不兼容"

    if target in ("minimax_h3", "h3"):
        if family == "minimax_h3":
            return "native", family, f"原生适配 MiniMax-H3（底模：{bm or 'MiniMax-H3'}）"
        return "incompatible", family, f"底模为「{bm or family}」，与 MiniMax-H3 33B 架构不兼容"

    if target in ("scail2",):
        if family == "wan21":
            return "native", family, f"原生适配 SCAIL-2 (Wan 2.1 14B 架构，底模：{bm or 'Wan 2.1 / SCAIL-2'})"
        if family in ("wan22_i2v", "wan22_t2v", "wan_other"):
            return "partial", family, f"同属 Wan 14B 家族（{bm or family}），在 SCAIL-2 上可尝试较低权重 (0.5–0.7)"
        return "incompatible", family, f"底模为「{bm or family}」，与 SCAIL-2 不兼容"

    if target in ("wan", "wan22", "wan22_i2v", "i2v", "wan22_animate", "animate"):
        if family == "wan22_i2v":
            return "native", family, f"原生适配 Wan 2.2 I2V-A14B（底模：{bm or 'Wan 2.2 I2V'}）"
        if family == "wan22_t2v":
            return "partial", family, f"底模为 {bm or 'Wan 2.2 T2V'}（文生视频版），在 I2V 中可能部分生效但动作贴合度较弱"
        if family in ("wan21", "wan_other"):
            return "partial", family, f"底模为 {bm or 'Wan 2.1'}，可在 Wan 2.2 Low Noise 阶段尝试，建议调低权重 (0.5–0.7)"
        if family == "wan22_5b":
            return "incompatible", family, f"底模为 {bm or 'Wan 2.2 5B'}（TI2V 5B 架构），与当前 14B MoE 权重维度不兼容"
        if family == "qwen_image":
            return "incompatible", family, f"该 LoRA 为 Qwen-Image 文生图专用（{bm}），请切换到「Qwen-Image 文生图」模式使用"
        return "incompatible", family, f"底模为「{bm or '未知架构'}」，无法加载到 Wan 2.2 14B I2V"

    if target in ("qwen", "qwen_image", "t2i"):
        if family == "qwen_image":
            return "native", family, f"原生适配 Qwen-Image 文生图（底模：{bm or 'Qwen'}）"
        if family.startswith("wan"):
            return "incompatible", family, f"该 LoRA 为 Wan 视频模型专用（{bm}），请切换到「Wan 2.2 图生视频」模式使用"
        return "incompatible", family, f"底模为「{bm or '未知架构'}」，无法加载到 Qwen-Image"

    return "partial", family, f"检测到架构：{bm or '未知'}"


def _is_installed(filename: str) -> bool:
    p = (MODELS_DIR / "loras").resolve() / filename
    return p.is_file() and p.stat().st_size > 1024 * 1024


def _inspect_civitai(url: str, target_model: str, token: str) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    model_id = None
    version_id = qs.get("modelVersionId", [None])[0]

    m_dl = re.search(r"/api/download/models/(\d+)", parsed.path)
    m_mod = re.search(r"/models/(\d+)", parsed.path)
    if m_dl:
        version_id = m_dl.group(1)
    elif m_mod:
        model_id = m_mod.group(1)
    else:
        raise ValueError("无法从该 Civitai 链接解析模型 ID，请粘贴模型详情页链接（如 https://civitai.com/models/2371603）")

    api_host = "civitai.red" if "civitai.red" in url.lower() else "civitai.com"
    # Fetch model metadata (and version metadata if only version_id was given)
    if version_id and not model_id:
        ver_data = _http_json(f"https://{api_host}/api/v1/model-versions/{version_id}", headers=headers)
        model_id = str(ver_data.get("modelId", ""))
        model_data = _http_json(f"https://{api_host}/api/v1/models/{model_id}", headers=headers) if model_id else {
            "id": model_id,
            "name": ver_data.get("model", {}).get("name") or ver_data.get("name") or f"Civitai #{version_id}",
            "type": ver_data.get("model", {}).get("type", "LORA"),
            "modelVersions": [ver_data],
        }
    else:
        model_data = _http_json(f"https://{api_host}/api/v1/models/{model_id}", headers=headers)

    mtype = (model_data.get("type") or "").upper()
    versions = model_data.get("modelVersions") or []
    if not versions:
        raise ValueError("该 Civitai 模型没有任何可下载版本")

    # Pick requested version or best matching version for target_model
    selected_ver = None
    if version_id:
        for v in versions:
            if str(v.get("id")) == str(version_id):
                selected_ver = v
                break
    if selected_ver is None:
        # Prefer a version matching target_model if multi-model Civitai listing (e.g. Lip Bite has Qwen + Wan 2.2!)
        for v in versions:
            c, _, _ = classify_compatibility(v.get("baseModel", ""), target_model, v.get("name", ""))
            if c == "native":
                selected_ver = v
                break
        if selected_ver is None:
            selected_ver = versions[0]

    base_model = selected_ver.get("baseModel") or "Unknown"
    ver_name = selected_ver.get("name") or ""

    # Gather files from selected_ver; if it's a Wan 2.2 High/Low pair split across two versions with same baseModel, include its sibling!
    candidate_versions = [selected_ver]
    sel_role = _infer_role(
        " ".join(f.get("name", "") for f in selected_ver.get("files", [])),
        ver_name,
    )
    if sel_role in ("high", "low"):
        want_role = "low" if sel_role == "high" else "high"
        for v in versions:
            if v.get("id") == selected_ver.get("id"):
                continue
            if (v.get("baseModel") or "").lower() != base_model.lower():
                continue
            r = _infer_role(" ".join(f.get("name", "") for f in v.get("files", [])), v.get("name", ""))
            if r == want_role:
                candidate_versions.append(v)
                break

    files_out: List[Dict[str, Any]] = []
    trigger_words: List[str] = []
    thumbnail = ""
    seen_names = set()

    for v in candidate_versions:
        for tw in v.get("trainedWords") or []:
            if tw and tw not in trigger_words:
                trigger_words.append(tw)
        if not thumbnail:
            for img in v.get("images") or []:
                if img.get("url") and img.get("type", "image") == "image":
                    thumbnail = img["url"]
                    break
        for f in v.get("files") or []:
            fname = Path(f.get("name") or "").name.replace(" ", "_")
            if not fname:
                continue
            # Only model weight files
            if not fname.lower().endswith((".safetensors", ".pt", ".pth", ".ckpt", ".bin")):
                continue
            if fname in seen_names:
                continue
            seen_names.add(fname)
            dl_url = f.get("downloadUrl") or f"https://{api_host}/api/download/models/{v['id']}"
            size_mb = round(float(f.get("sizeKB") or 0) / 1024.0, 1)
            role = _infer_role(fname, v.get("name", ""))
            files_out.append(
                {
                    "name": fname,
                    "url": dl_url,
                    "role": role,
                    "size_mb": size_mb,
                    "version_id": v.get("id"),
                    "version_name": v.get("name", ""),
                    "installed": _is_installed(fname),
                }
            )

    # Sort high before low
    role_order = {"high": 0, "low": 1, "single": 2}
    files_out.sort(key=lambda x: role_order.get(x["role"], 9))

    filename_hint = " ".join(f["name"] for f in files_out) + " " + (model_data.get("name") or "")
    compat, family, reason = classify_compatibility(base_model, target_model, filename_hint)
    if mtype and mtype not in ("LORA", "LOCON", "DORA"):
        compat = "incompatible"
        reason = f"该资源类型为「{mtype}」，不是 LoRA 权重"

    return {
        "ok": True,
        "source": "civitai",
        "model_id": str(model_data.get("id") or model_id),
        "name": model_data.get("name") or f"Civitai #{model_id}",
        "model_type": mtype or "LORA",
        "base_model": base_model,
        "detected_family": family,
        "compat": compat,
        "reason": reason,
        "trigger_words": trigger_words[:8],
        "thumbnail": thumbnail,
        "source_url": f"https://{api_host}/models/{model_id}",
        "files": files_out,
        "all_versions_count": len(versions),
    }


def _inspect_huggingface(url: str, target_model: str) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError("无法解析 HuggingFace 仓库路径，请提供完整仓库或文件链接")
    repo_id = f"{parts[0]}/{parts[1]}"

    # Direct file URL (blob or resolve)
    direct_file = None
    if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
        branch = parts[3]
        subpath = "/".join(parts[4:])
        direct_file = (branch, subpath)

    info = _http_json(f"https://huggingface.co/api/models/{repo_id}")
    tags = info.get("tags") or []
    card = info.get("cardData") or {}
    base_model = card.get("base_model") or ""
    if isinstance(base_model, list):
        base_model = ", ".join(str(x) for x in base_model)
    if not base_model:
        for t in tags:
            if t.startswith("base_model:"):
                base_model = t.split(":", 1)[1]
                break

    siblings = info.get("siblings") or []
    files_out: List[Dict[str, Any]] = []
    if direct_file:
        branch, subpath = direct_file
        fname = Path(subpath).name.replace(" ", "_")
        dl_url = f"https://huggingface.co/{repo_id}/resolve/{branch}/{subpath}"
        files_out.append(
            {
                "name": fname,
                "url": dl_url,
                "role": _infer_role(fname),
                "size_mb": 0.0,
                "installed": _is_installed(fname),
            }
        )
    else:
        for s in siblings:
            rname = s.get("rfilename") or ""
            if rname.lower().endswith(".safetensors"):
                fname = Path(rname).name.replace(" ", "_")
                dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rname)}"
                files_out.append(
                    {
                        "name": fname,
                        "url": dl_url,
                        "role": _infer_role(fname),
                        "size_mb": 0.0,
                        "installed": _is_installed(fname),
                    }
                )

    hint = repo_id + " " + " ".join(f["name"] for f in files_out)
    compat, family, reason = classify_compatibility(base_model or repo_id, target_model, hint)
    return {
        "ok": True,
        "source": "huggingface",
        "model_id": repo_id,
        "name": repo_id.split("/")[-1],
        "model_type": "LORA",
        "base_model": base_model or family,
        "detected_family": family,
        "compat": compat,
        "reason": reason,
        "trigger_words": [],
        "thumbnail": "",
        "source_url": f"https://huggingface.co/{repo_id}",
        "files": files_out[:12],
    }


def inspect_lora_url(url: str, target_model: str = "wan22_i2v", civitai_token: str = "") -> Dict[str, Any]:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("请输入合法的 http(s) 链接（支持 Civitai 模型页/直链或 HuggingFace 链接）")
    token = (civitai_token or CIVITAI_API_TOKEN or "").strip()
    low = url.lower()
    if "civitai.com" in low or "civitai.red" in low:
        return _inspect_civitai(url, target_model, token)
    if "huggingface.co" in low or "hf-mirror.com" in low:
        return _inspect_huggingface(url, target_model)
    # Generic direct URL
    parsed = urllib.parse.urlparse(url)
    fname = Path(urllib.parse.unquote(parsed.path)).name.replace(" ", "_") or "custom_lora.safetensors"
    compat, family, reason = classify_compatibility("", target_model, fname)
    return {
        "ok": True,
        "source": "direct",
        "name": fname,
        "model_type": "LORA",
        "base_model": "Unknown",
        "detected_family": family,
        "compat": "partial" if compat == "incompatible" else compat,
        "reason": "直链无法自动读取模型卡片元数据，请确认其与当前模型匹配后再下载",
        "trigger_words": [],
        "thumbnail": "",
        "source_url": url,
        "files": [{"name": fname, "url": url, "role": _infer_role(fname), "size_mb": 0.0, "installed": _is_installed(fname)}],
    }


def _meta_path() -> Path:
    return (MODELS_DIR / "loras").resolve() / META_FILE


def load_lora_meta() -> Dict[str, Dict[str, Any]]:
    p = _meta_path()
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return {}


def save_lora_meta_entries(entries: Dict[str, Dict[str, Any]]) -> None:
    p = _meta_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = load_lora_meta()
    cur.update(entries)
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")


def list_enriched_loras() -> List[Dict[str, Any]]:
    """Return installed LoRAs enriched with detected role, high/low pair info, and saved metadata."""
    loras_dir = (MODELS_DIR / "loras").resolve()
    meta = load_lora_meta()
    items: List[Dict[str, Any]] = []
    if not loras_dir.exists():
        return items

    raw_files = [
        p for p in sorted(loras_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".safetensors", ".pt", ".pth", ".ckpt", ".bin"}
    ]
    names = [p.relative_to(loras_dir).as_posix() for p in raw_files]

    for p, rel in zip(raw_files, names):
        m = meta.get(rel) or meta.get(p.name) or {}
        role = m.get("role") or _infer_role(p.name)
        base_model = m.get("base_model") or ""
        if not base_model:
            _, fam, _ = classify_compatibility("", "auto", p.name)
            base_model = {
                "wan22_i2v": "Wan 2.2 I2V",
                "qwen_image": "Qwen-Image",
                "wan21": "Wan 2.1",
            }.get(fam, "Unknown")
        # Attempt auto-pairing high <-> low by filename swap
        pair_name = m.get("pair_name") or ""
        if not pair_name and role in ("high", "low"):
            swapped = (
                re.sub(r"high", "low", rel, flags=re.IGNORECASE)
                if role == "high"
                else re.sub(r"low", "high", rel, flags=re.IGNORECASE)
            )
            if swapped != rel and swapped in names:
                pair_name = swapped
        is_builtin = p.name in {
            "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
        }
        items.append(
            {
                "name": rel,
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                "role": role,
                "pair_name": pair_name or None,
                "base_model": base_model,
                "trigger_words": m.get("trigger_words") or [],
                "source_url": m.get("source_url") or "",
                "builtin": is_builtin,
            }
        )
    return items
