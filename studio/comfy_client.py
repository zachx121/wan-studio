"""Zero-dependency ComfyUI REST API client using Python standard library."""
import json
import mimetypes
import shutil
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .comfy_ws import COMFY_CLIENT_ID
from .config import COMFYUI_API_URL, COMFYUI_DIR, INPUTS_DIR, MODELS_DIR, OUTPUTS_DIR


class ComfyClient:
    def __init__(self, base_url: str = COMFYUI_API_URL):
        self.base_url = base_url.rstrip("/")

    def _request_json(self, path: str, method: str = "GET", payload: Optional[Dict] = None, timeout: int = 10) -> Dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def health(self) -> Dict[str, Any]:
        try:
            stats = self._request_json("/system_stats", timeout=2)
            queue = self._request_json("/queue", timeout=2)
            devices = stats.get("devices", [])
            gpu_info = devices[0] if devices else {}
            return {
                "online": True,
                "url": self.base_url,
                "running": len(queue.get("queue_running", [])),
                "pending": len(queue.get("queue_pending", [])),
                "device_name": gpu_info.get("name", ""),
                "vram_total": gpu_info.get("vram_total", 0),
                "vram_free": gpu_info.get("vram_free", 0),
            }
        except Exception as e:
            return {
                "online": False,
                "url": self.base_url,
                "running": 0,
                "pending": 0,
                "error": str(e),
            }

    def upload_image(self, data: bytes, filename: str, archive: bool = True) -> Dict[str, Any]:
        safe_name = Path(filename).name.replace(" ", "_")
        if not safe_name:
            safe_name = f"upload_{uuid.uuid4().hex[:8]}.png"

        # Always save a copy to local INPUTS_DIR so Asset Library & offline mode work
        INPUTS_DIR.mkdir(parents=True, exist_ok=True)
        local_dest = INPUTS_DIR / safe_name
        if local_dest.exists():
            stem, suf = local_dest.stem, local_dest.suffix
            safe_name = f"{stem}_{uuid.uuid4().hex[:6]}{suf}"
            local_dest = INPUTS_DIR / safe_name
        if archive:
            local_dest.write_bytes(data)

        # Fast path: when INPUTS_DIR and COMFYUI_DIR/input resolve to the exact same directory
        # (standard on Colab & RunPod), avoid redundant HTTP multipart upload + duplicate Drive FUSE write!
        comfy_input_dir = (COMFYUI_DIR / "input").resolve()
        same_input_dir = False
        try:
            same_input_dir = archive and comfy_input_dir.is_dir() and (INPUTS_DIR.resolve() == comfy_input_dir)
        except Exception:
            same_input_dir = False

        if same_input_dir:
            return {
                "name": safe_name,
                "local_rel": safe_name,
                "url": f"/api/media/inputs/{safe_name}",
                "uploaded_to_comfy": True,
            }

        # Forward to ComfyUI /upload/image only when ComfyUI is remote or uses a separate input directory
        comfy_name = safe_name
        uploaded_to_comfy = False
        try:
            boundary = f"----WanStudio{uuid.uuid4().hex}"
            mime, _ = mimetypes.guess_type(safe_name)
            mime = mime or "application/octet-stream"
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="image"; filename="{safe_name}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode("utf-8") + data + (
                f"\r\n--{boundary}\r\n"
                f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
                f"--{boundary}--\r\n"
            ).encode("utf-8")

            req = urllib.request.Request(
                f"{self.base_url}/upload/image",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                comfy_name = res.get("name", safe_name)
                uploaded_to_comfy = True
        except Exception:
            pass

        return {
            "name": comfy_name,
            "local_rel": safe_name,
            "url": f"/api/media/inputs/{safe_name}",
            "uploaded_to_comfy": uploaded_to_comfy,
        }

    def copy_asset_to_comfy_input(self, category: str, rel_path: str) -> Dict[str, Any]:
        """Use an existing asset from outputs/ or inputs/ as ComfyUI input image."""
        root = OUTPUTS_DIR if category == "outputs" else INPUTS_DIR
        src = (root / rel_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Asset not found: {category}/{rel_path}")
        if category == "inputs" and src.parent == INPUTS_DIR.resolve():
            return {
                "name": src.name,
                "local_rel": src.name,
                "url": f"/api/media/inputs/{src.name}",
                "uploaded_to_comfy": True,
            }
        return self.upload_image(src.read_bytes(), src.name, archive=(category != "inputs"))

    def queue_prompt(self, workflow: Dict[str, Any], client_id: Optional[str] = None) -> Dict[str, Any]:
        cid = client_id or COMFY_CLIENT_ID
        payload = {"prompt": workflow, "client_id": cid}
        try:
            res = self._request_json("/prompt", method="POST", payload=payload, timeout=15)
            return {"ok": True, "prompt_id": res.get("prompt_id"), "number": res.get("number"), "node_errors": res.get("node_errors", {})}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            return {"ok": False, "error": f"ComfyUI HTTP {e.code}: {err_body}"}
        except Exception as e:
            return {"ok": False, "error": f"ComfyUI 引擎未连接或响应超时: {e}"}

    def interrupt(self) -> Dict[str, Any]:
        try:
            self._request_json("/interrupt", method="POST", payload={}, timeout=5)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def delete_queued_prompt(self, prompt_id: str) -> Dict[str, Any]:
        """Remove a specific pending prompt from ComfyUI's queue without interrupting the active job."""
        if not prompt_id:
            return {"ok": False, "error": "Missing prompt_id"}
        try:
            self._request_json("/queue", method="POST", payload={"delete": [str(prompt_id)]}, timeout=5)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def clear_pending_queue(self) -> Dict[str, Any]:
        """Clear all pending (queued) prompts in ComfyUI without interrupting the currently running job."""
        try:
            self._request_json("/queue", method="POST", payload={"clear": True}, timeout=5)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def get_job_status(self, prompt_id: str) -> Dict[str, Any]:
        # 1. Check history first
        try:
            hist = self._request_json(f"/history/{urllib.parse.quote(prompt_id)}", timeout=5)
            if prompt_id in hist:
                entry = hist[prompt_id]
                status_obj = entry.get("status", {})
                status_str = status_obj.get("status_str", "success")
                messages = status_obj.get("messages", [])
                err_msg = ""
                if status_str == "error":
                    for msg in messages:
                        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                            info = msg[1] if isinstance(msg[1], dict) else {}
                            ntype = info.get("node_type", "")
                            emsg = info.get("exception_message", "")
                            err_msg = f"[{ntype}] {emsg}".strip() if ntype else str(emsg)
                            break
                outputs = self._extract_outputs(entry.get("outputs", {}))
                return {
                    "prompt_id": prompt_id,
                    "state": "error" if status_str == "error" else "completed",
                    "error": err_msg,
                    "messages": messages,
                    "outputs": outputs,
                }
        except Exception as e:
            return {"prompt_id": prompt_id, "state": "offline", "error": str(e), "outputs": []}

        # 2. Check active queue
        try:
            q = self._request_json("/queue", timeout=5)
            for item in q.get("queue_running", []):
                if len(item) >= 2 and item[1] == prompt_id:
                    return {"prompt_id": prompt_id, "state": "running", "outputs": []}
            for idx, item in enumerate(q.get("queue_pending", [])):
                if len(item) >= 2 and item[1] == prompt_id:
                    return {"prompt_id": prompt_id, "state": "queued", "queue_position": idx + 1, "outputs": []}
        except Exception:
            pass

        return {"prompt_id": prompt_id, "state": "unknown", "outputs": []}

    def _extract_outputs(self, outputs_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        fallback_results: List[Dict[str, Any]] = []
        for node_id, node_out in outputs_dict.items():
            for key in ("images", "gifs", "videos"):
                for item in node_out.get(key, []) or []:
                    fname = item.get("filename")
                    sub = item.get("subfolder", "")
                    ftype = item.get("type", "output")
                    if not fname or ftype == "input":
                        continue
                    rel = f"{sub}/{fname}".lstrip("/") if sub else fname
                    ext = Path(fname).suffix.lower()
                    media_type = "video" if ext in {".mp4", ".webm", ".mov", ".mkv", ".gif"} else "image"
                    # Prefer local media route if file exists in OUTPUTS_DIR, else proxy ComfyUI /view
                    local_file = OUTPUTS_DIR / rel
                    if local_file.is_file():
                        url = f"/api/media/outputs/{rel}"
                    else:
                        qs = urllib.parse.urlencode({"filename": fname, "subfolder": sub, "type": ftype})
                        url = f"/api/comfy-view?{qs}"
                    entry = {
                        "node_id": node_id,
                        "filename": fname,
                        "subfolder": sub,
                        "rel_path": rel,
                        "type": media_type,
                        "url": url,
                    }
                    if ftype == "output":
                        results.append(entry)
                    else:
                        fallback_results.append(entry)
        return results if results else fallback_results

    def proxy_view(self, query_string: str):
        url = f"{self.base_url}/view?{query_string}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read(), resp.headers.get("Content-Type", "application/octet-stream")

    def scan_local_models(self) -> Dict[str, List[Dict[str, Any]]]:
        categories = ["diffusion_models", "text_encoders", "vae", "loras", "checkpoints", "clip_vision"]
        out: Dict[str, List[Dict[str, Any]]] = {}
        for cat in categories:
            d = (MODELS_DIR / cat).resolve()
            items = []
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix.lower() in {".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"}:
                        rel = p.relative_to(d).as_posix()
                        items.append(
                            {
                                "name": rel,
                                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                            }
                        )
            out[cat] = items
        return out


client = ComfyClient()
