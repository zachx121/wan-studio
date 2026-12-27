"""Background model & LoRA downloader (HuggingFace + Civitai with optional token)."""
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List

from .config import CIVITAI_API_TOKEN, MODEL_PACKS, MODELS_DIR

ALLOWED_SUBDIRS = {"loras", "diffusion_models", "text_encoders", "vae", "checkpoints", "clip_vision"}


class DownloadManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.tasks: Dict[str, Dict[str, Any]] = {}

    def list_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(self.tasks.values(), key=lambda x: x["created_at"], reverse=True)

    def clear_finished(self) -> int:
        with self._lock:
            to_del = [tid for tid, t in self.tasks.items() if t.get("status") in ("completed", "error")]
            for tid in to_del:
                self.tasks.pop(tid, None)
            return len(to_del)

    def start_download(
        self,
        url: str,
        subdir: str = "loras",
        filename: str = "",
        civitai_token: str = "",
    ) -> Dict[str, Any]:
        if subdir not in ALLOWED_SUBDIRS:
            raise ValueError(f"Unsupported target folder: {subdir}")
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("Invalid URL")

        task_id = uuid.uuid4().hex[:10]
        dest_dir = MODELS_DIR / subdir
        dest_dir.mkdir(parents=True, exist_ok=True)

        if not filename:
            parsed = urllib.parse.urlparse(url)
            guess = Path(urllib.parse.unquote(parsed.path)).name
            filename = guess if ("." in guess and len(guess) > 3) else f"model_{task_id}.safetensors"
        filename = Path(filename).name.replace(" ", "_")

        # Deduplicate already queued/downloading task for the exact same destination
        with self._lock:
            for existing in self.tasks.values():
                if (
                    existing["subdir"] == subdir
                    and existing["filename"] == filename
                    and existing["status"] in ("queued", "downloading")
                ):
                    return existing

        task = {
            "id": task_id,
            "url": url,
            "subdir": subdir,
            "filename": filename,
            "status": "queued",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "progress": 0.0,
            "speed_mbps": 0.0,
            "error": "",
            "created_at": time.time(),
        }
        with self._lock:
            self.tasks[task_id] = task

        token = (civitai_token or CIVITAI_API_TOKEN or "").strip()
        t = threading.Thread(
            target=self._run_download,
            args=(task_id, url, dest_dir, filename, token),
            daemon=True,
        )
        t.start()
        return task

    @staticmethod
    def is_model_file_installed(subdir: str, filename: str) -> bool:
        base_dir = (MODELS_DIR / subdir).resolve()
        dest = base_dir / filename
        if dest.is_file() and dest.stat().st_size > 1024 * 1024:
            return True
        # Accept bf16/fp32 sibling for Lightning LoRAs
        if subdir == "loras" and ("-bf16." in filename or "-fp32." in filename):
            alt = filename.replace("-bf16.", "-fp32.") if "-bf16." in filename else filename.replace("-fp32.", "-bf16.")
            alt_path = base_dir / alt
            if alt_path.is_file() and alt_path.stat().st_size > 1024 * 1024:
                return True
        return False

    def missing_pack_files(self, pack_id: str, include_optional: bool = False) -> List[Dict[str, Any]]:
        pack = MODEL_PACKS.get(pack_id)
        if not pack:
            return []
        missing = []
        for f in pack["files"]:
            if not include_optional and f.get("optional"):
                continue
            if not self.is_model_file_installed(f["subdir"], f["filename"]):
                missing.append(f)
        return missing

    def start_pack_download(self, pack_id: str, include_optional: bool = True) -> List[Dict[str, Any]]:
        pack = MODEL_PACKS.get(pack_id)
        if not pack:
            raise ValueError(f"Unknown model pack: {pack_id}")
        started = []
        for f in pack["files"]:
            if not include_optional and f.get("optional"):
                continue
            if self.is_model_file_installed(f["subdir"], f["filename"]):
                continue
            started.append(self.start_download(f["url"], f["subdir"], f["filename"]))
        return started

    def _run_download(self, task_id: str, url: str, dest_dir: Path, filename: str, token: str):
        final_path = dest_dir / filename
        part_path = dest_dir / f"{filename}.part"
        with self._lock:
            self.tasks[task_id]["status"] = "downloading"

        try:
            req_url = url
            headers = {"User-Agent": "Mozilla/5.0 WanStudio/0.1"}
            if token and ("civitai.com" in url.lower() or "civitai.red" in url.lower()):
                headers["Authorization"] = f"Bearer {token}"
                sep = "&" if "?" in req_url else "?"
                if "token=" not in req_url:
                    req_url = f"{req_url}{sep}token={urllib.parse.quote(token)}"

            req = urllib.request.Request(req_url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                # Honor Content-Disposition filename cleanly (strip trailing ; and quotes)
                cd = resp.headers.get("Content-Disposition", "")
                m_cd = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd, flags=re.IGNORECASE)
                if m_cd:
                    cd_name = urllib.parse.unquote(m_cd.group(1)).strip().strip('"').strip("'").rstrip(";")
                    cd_name = Path(cd_name).name.replace(" ", "_")
                    if cd_name and "." in cd_name:
                        filename = cd_name
                        final_path = dest_dir / filename
                        part_path = dest_dir / f"{filename}.part"
                        with self._lock:
                            self.tasks[task_id]["filename"] = filename

                total = int(resp.headers.get("Content-Length") or 0)
                with self._lock:
                    self.tasks[task_id]["total_bytes"] = total

                downloaded = 0
                t0 = time.time()
                chunk_size = 1024 * 1024  # 1 MB
                with open(part_path, "wb") as fp:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        fp.write(buf)
                        downloaded += len(buf)
                        elapsed = max(0.05, time.time() - t0)
                        speed = downloaded / (1024 * 1024) / elapsed
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        with self._lock:
                            self.tasks[task_id]["downloaded_bytes"] = downloaded
                            self.tasks[task_id]["progress"] = round(pct, 1)
                            self.tasks[task_id]["speed_mbps"] = round(speed, 2)

            os.replace(part_path, final_path)
            # Async mirror newly downloaded custom LoRAs to Google Drive backup dir (if configured on Colab NVMe mode)
            drive_loras_dir = os.environ.get("WAN_DRIVE_LORAS_DIR", "").strip()
            if drive_loras_dir and dest_dir.name == "loras":
                def _mirror_to_drive(src_file: Path, dst_root: str):
                    try:
                        d_root = Path(dst_root)
                        d_root.mkdir(parents=True, exist_ok=True)
                        dst_file = d_root / src_file.name
                        if not dst_file.is_file() or dst_file.stat().st_size != src_file.stat().st_size:
                            tmp_dst = d_root / f".{src_file.name}.tmp"
                            import shutil as _shutil
                            _shutil.copyfile(src_file, tmp_dst)
                            os.replace(tmp_dst, dst_file)
                    except Exception:
                        pass
                threading.Thread(target=_mirror_to_drive, args=(final_path, drive_loras_dir), daemon=True).start()
            with self._lock:
                self.tasks[task_id]["status"] = "completed"
                self.tasks[task_id]["progress"] = 100.0
        except Exception as e:
            if part_path.exists():
                try:
                    part_path.unlink()
                except Exception:
                    pass
            with self._lock:
                self.tasks[task_id]["status"] = "error"
                self.tasks[task_id]["error"] = str(e)


downloader = DownloadManager()
