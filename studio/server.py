"""Wan Studio HTTP server (zero external web framework dependencies)."""
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import assets, comfy_client, comfy_ws, config, downloader, eta_estimator, lora_inspector, telemetry, wan_jobs, workflows

_HOT_CACHE_DIR = Path("/tmp/wan_media_hotcache")
_HOT_CACHE_MAX_FILE = 100 * 1024 * 1024  # Cache files <= 100 MB on local NVMe
_HOT_CACHE_MAX_TOTAL = 512 * 1024 * 1024  # 512 MB LRU cap
_hot_cache_lock = threading.Lock()


def _resolve_nvme_hot_file(file_path: Path) -> Path:
    """
    Serve recently generated/viewed media from fast local NVMe SSD (/tmp) instead of
    re-reading Google Drive FUSE on every preview/download request.
    Falls back transparently to original file_path on any error or files > 100 MB.
    """
    try:
        sp = str(file_path)
        # Only mirror when file resides on slow FUSE (e.g. /content/drive)
        if "/drive/" not in sp and not sp.startswith("/content/drive"):
            return file_path
        st = file_path.stat()
        if st.st_size <= 0 or st.st_size > _HOT_CACHE_MAX_FILE:
            return file_path
        key = hashlib.md5(f"{sp}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()
        _HOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached = _HOT_CACHE_DIR / f"{key}{file_path.suffix.lower()}"
        if cached.is_file() and cached.stat().st_size == st.st_size:
            try:
                os.utime(cached, None)
            except Exception:
                pass
            return cached
        with _hot_cache_lock:
            if cached.is_file() and cached.stat().st_size == st.st_size:
                return cached
            tmp = _HOT_CACHE_DIR / f".tmp_{key}_{os.getpid()}"
            shutil.copyfile(file_path, tmp)
            os.replace(tmp, cached)
            # Prune LRU if over 512 MB
            entries = sorted(
                (p for p in _HOT_CACHE_DIR.iterdir() if p.is_file() and not p.name.startswith(".tmp_")),
                key=lambda p: p.stat().st_mtime,
            )
            total = sum(p.stat().st_size for p in entries)
            for old in entries:
                if total <= _HOT_CACHE_MAX_TOTAL or old == cached:
                    break
                try:
                    sz = old.stat().st_size
                    old.unlink()
                    total -= sz
                except Exception:
                    pass
        return cached
    except Exception:
        return file_path

ws_listener = comfy_ws.ComfyWSListener(on_event=wan_jobs.tracker.on_comfy_event)


def _current_gpu_name() -> str:
    g = telemetry.monitor.gpu_name
    if g and "No NVIDIA" not in g:
        return g
    try:
        h = comfy_client.client.health()
        if h.get("device_name"):
            return str(h["device_name"])
    except Exception:
        pass
    return g or ""


def _prepare_animate_driving_video(video_name: str, target_fps: int = 16) -> Tuple[str, Optional[int]]:
    """
    Pre-resample driving video to exact target_fps (default 16) via ffmpeg so WanAnimateToVideo
    runs at 1.0x real-time speed with synced audio instead of 0.53x slow-motion on 30fps uploads.
    Returns (comfy_input_filename, frame_count_or_None).
    """
    src = (config.INPUTS_DIR / Path(video_name).name).resolve()
    if not src.is_file():
        # Also check ComfyUI's native input directory if different from INPUTS_DIR
        alt = (config.COMFYUI_DIR / "input" / Path(video_name).name).resolve()
        if alt.is_file():
            src = alt
        else:
            return video_name, None

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        return video_name, None

    def _probe_frames_and_fps(path: Path) -> Tuple[Optional[int], Optional[float]]:
        if not ffprobe_bin:
            return None, None
        try:
            out = subprocess.check_output(
                [
                    ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=r_frame_rate,nb_frames:format=duration",
                    "-of", "json", str(path),
                ],
                text=True,
                timeout=10,
            )
            info = json.loads(out)
            stream = (info.get("streams") or [{}])[0]
            fps_s = stream.get("r_frame_rate", "")
            fps_val = None
            if "/" in fps_s:
                n, d = fps_s.split("/", 1)
                if float(d) > 0:
                    fps_val = float(n) / float(d)
            nb = stream.get("nb_frames")
            if nb and str(nb).isdigit() and int(nb) > 0:
                return int(nb), fps_val
            dur = float((info.get("format") or {}).get("duration") or 0)
            if dur > 0 and fps_val:
                return max(1, int(round(dur * fps_val))), fps_val
        except Exception:
            pass
        return None, None

    src_frames, src_fps = _probe_frames_and_fps(src)
    # If already at target_fps (within 0.5 fps tolerance), use directly without re-encoding
    if src_fps and abs(src_fps - float(target_fps)) <= 0.5:
        return video_name, src_frames

    st = src.stat()
    tag = hashlib.md5(f"{src.name}:{st.st_size}:{int(st.st_mtime)}:{target_fps}".encode()).hexdigest()[:8]
    out_name = f"{src.stem}_{target_fps}fps_{tag}.mp4"
    out_path = config.INPUTS_DIR / out_name
    if not out_path.is_file() or out_path.stat().st_size < 1024:
        # Always transcode on fast local /tmp NVMe SSD (never run ffmpeg -movflags +faststart directly on Drive FUSE!)
        tmp_out = Path("/tmp") / f"wan_resample_{tag}_{out_name}"
        cmd = [
            ffmpeg_bin, "-y", "-i", str(src),
            "-vf", f"fps={int(target_fps)}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(tmp_out),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
            shutil.copyfile(tmp_out, out_path)
            try:
                tmp_out.unlink()
            except Exception:
                pass
        except Exception:
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except Exception:
                pass
            return video_name, src_frames

    # Ensure ComfyUI input dir has the resampled video if COMFYUI_DIR/input differs from INPUTS_DIR
    comfy_input_dir = (config.COMFYUI_DIR / "input").resolve()
    if comfy_input_dir.is_dir():
        target_in_comfy = comfy_input_dir / out_name
        if comfy_input_dir != config.INPUTS_DIR.resolve() and not target_in_comfy.is_file():
            try:
                shutil.copy2(out_path, target_in_comfy)
            except Exception:
                pass
    else:
        # Remote ComfyUI backend: push via /upload/image
        try:
            res = comfy_client.client.upload_image(out_path.read_bytes(), out_name, archive=False)
            out_name = res.get("name", out_name)
        except Exception:
            pass

    new_frames, _ = _probe_frames_and_fps(out_path)
    return out_name, new_frames


class WanStudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet noisy polling logs
        if args and any(p in str(args[0]) for p in ("/api/telemetry", "/api/job/", "/api/status", "/api/wan/health", "/api/wan/jobs")):
            return
        super().log_message(format, *args)

    def _send_json(self, data: Any, status: int = 200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file_with_range(self, file_path: Path, content_type: str, download: bool = False):
        orig_name = file_path.name
        serve_path = _resolve_nvme_hot_file(file_path)
        st = serve_path.stat()
        size = st.st_size
        etag = f'"{size}-{int(file_path.stat().st_mtime)}"'
        if not download and self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            return

        disp_header = None
        if download:
            ascii_fn = re.sub(r"[^\x20-\x7e]", "_", orig_name).replace('"', "_")
            safe_fn = urllib.parse.quote(orig_name)
            disp_header = f'attachment; filename="{ascii_fn}"; filename*=UTF-8\'\'{safe_fn}'
        cache_ctrl = "no-store" if download else "private, max-age=3600"

        chunk_sz = 262144  # 256 KB streaming chunks (4x larger than 64KB for FUSE + tunnel throughput)
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                spec = range_header.replace("bytes=", "").split(",")[0]
                start_s, end_s = spec.split("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                chunk_len = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(chunk_len))
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_ctrl)
                if disp_header:
                    self.send_header("Content-Disposition", disp_header)
                self.end_headers()
                with open(serve_path, "rb") as fp:
                    fp.seek(start)
                    remaining = chunk_len
                    while remaining > 0:
                        buf = fp.read(min(chunk_sz, remaining))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        remaining -= len(buf)
                self.wfile.flush()
                return
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                pass

        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache_ctrl)
            if disp_header:
                self.send_header("Content-Disposition", disp_header)
            self.end_headers()
            with open(serve_path, "rb") as fp:
                while True:
                    buf = fp.read(chunk_sz)
                    if not buf:
                        break
                    self.wfile.write(buf)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/api/wan/health", "/api/status", "/api/models", "/api/wan/loras", "/api/wan/jobs"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        if path.startswith("/api/media/") or path.startswith("/api/wan/media/"):
            prefix = "/api/wan/media/" if path.startswith("/api/wan/media/") else "/api/media/"
            rest = urllib.parse.unquote(path[len(prefix) :])
            parts = rest.split("/", 1)
            if len(parts) == 2:
                file_path, mime = assets.resolve_media_path(parts[0], parts[1])
                if file_path and file_path.is_file():
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", mime)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(file_path.stat().st_size))
                    self.end_headers()
                    return
            return self.send_error(HTTPStatus.NOT_FOUND)
        self.send_response(HTTPStatus.OK)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/wan/health":
                health = comfy_client.client.health()
                packs_ready = {}
                for pid in config.MODEL_PACKS:
                    packs_ready[pid] = len(downloader.downloader.missing_pack_files(pid, include_optional=False)) == 0
                gpu_name = health.get("device_name") or telemetry.monitor.gpu_name
                cal_info = eta_estimator.estimator.calibration_snapshot(gpu_name=gpu_name)
                return self._send_json(
                    {
                        "ok": True,
                        "online": bool(health.get("online")),
                        "ws_connected": bool(ws_listener.connected),
                        "comfy_public_url": config.COMFYUI_PUBLIC_URL,
                        "models_ready": packs_ready,
                        "gpu_name": gpu_name,
                        "gpu_tier": cal_info["gpu_tier"],
                        "gpu_factor": cal_info["gpu_factor"],
                        "eta_calibration": cal_info,
                        "running": health.get("running", 0),
                        "pending": health.get("pending", 0),
                    }
                )

            if path in ("/api/estimate", "/api/wan/estimate"):
                params = {k: v[0] for k, v in qs.items() if v}
                for bk in ("use_lightning", "auto_face_lock", "preserve_makeup"):
                    if bk in params:
                        params[bk] = str(params[bk]).lower() in ("1", "true", "yes")
                kind = params.get("kind") or params.get("mode") or "minimax_h3"
                return self._send_json(eta_estimator.estimator.estimate(kind, params, gpu_name=_current_gpu_name()))

            if path == "/api/wan/loras":
                return self._send_json({"ok": True, "items": lora_inspector.list_enriched_loras()})

            if path == "/api/wan/jobs":
                return self._send_json({"ok": True, "jobs": wan_jobs.tracker.list_jobs()})

            if path == "/api/status":
                health = comfy_client.client.health()
                return self._send_json(
                    {
                        "comfy": health,
                        "comfy_public_url": config.COMFYUI_PUBLIC_URL,
                        "models_dir": str(config.MODELS_DIR),
                        "outputs_dir": str(config.OUTPUTS_DIR),
                    }
                )

            if path == "/api/telemetry":
                return self._send_json(telemetry.monitor.snapshot())

            if path == "/api/models":
                installed = comfy_client.client.scan_local_models()
                packs_status = {}
                for pid, pack in config.MODEL_PACKS.items():
                    files_state = []
                    installed_cnt = 0
                    for f in pack["files"]:
                        p = config.MODELS_DIR / f["subdir"] / f["filename"]
                        ok = p.is_file() and p.stat().st_size > 1024 * 1024
                        if ok:
                            installed_cnt += 1
                        files_state.append({**f, "installed": ok})
                    packs_status[pid] = {
                        "name": pack["name"],
                        "desc": pack["desc"],
                        "total_gb": pack["total_gb"],
                        "installed_count": installed_cnt,
                        "total_count": len(pack["files"]),
                        "files": files_state,
                    }
                return self._send_json(
                    {
                        "installed": installed,
                        "packs": packs_status,
                        "downloads": downloader.downloader.list_tasks(),
                    }
                )

            if path == "/api/assets":
                category = qs.get("category", ["outputs"])[0]
                folder = qs.get("folder", [""])[0]
                return self._send_json(assets.list_assets(category, folder))

            if path.startswith("/api/media/") or path.startswith("/api/wan/media/"):
                prefix = "/api/wan/media/" if path.startswith("/api/wan/media/") else "/api/media/"
                rest = urllib.parse.unquote(path[len(prefix) :])
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                file_path, mime = assets.resolve_media_path(parts[0], parts[1])
                if not file_path:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                want_dl = qs.get("download", ["0"])[0] in ("1", "true", "yes")
                return self._serve_file_with_range(file_path, mime, download=want_dl)

            if path in ("/api/comfy-view", "/api/wan/comfy-view"):
                # Fast path: stream directly from local OUTPUTS_DIR / INPUTS_DIR with Range support
                # (bypasses ComfyUI :8188 event-loop contention & full-file memory buffering)
                fname = qs.get("filename", [""])[0]
                sub = qs.get("subfolder", [""])[0]
                ftype = qs.get("type", ["output"])[0]
                want_dl = qs.get("download", ["0"])[0] in ("1", "true", "yes")
                if fname and ftype in ("output", "input"):
                    base_dir = config.OUTPUTS_DIR if ftype == "output" else config.INPUTS_DIR
                    cand = (base_dir / sub / fname).resolve() if sub else (base_dir / fname).resolve()
                    try:
                        if str(cand).startswith(str(base_dir.resolve())) and cand.is_file():
                            mime, _ = mimetypes.guess_type(str(cand))
                            return self._serve_file_with_range(cand, mime or "application/octet-stream", download=want_dl)
                    except Exception:
                        pass
                data, mime = comfy_client.client.proxy_view(parsed.query)
                return self._send_bytes(data, mime)

            if path.startswith("/api/job/"):
                pid = path[len("/api/job/") :]
                return self._send_json(comfy_client.client.get_job_status(pid))

            if path == "/api/workflow-templates":
                templates = []
                if config.WORKFLOWS_DIR.exists():
                    for p in sorted(config.WORKFLOWS_DIR.glob("*.json")):
                        templates.append({"name": p.name, "content": json.loads(p.read_text("utf-8"))})
                return self._send_json({"templates": templates})

            # Static frontend files
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            static_path = (config.WEB_DIR / rel).resolve()
            if not str(static_path).startswith(str(config.WEB_DIR.resolve())) or not static_path.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            mime, _ = mimetypes.guess_type(str(static_path))
            return self._send_bytes(static_path.read_bytes(), mime or "application/octet-stream")

        except Exception as e:
            return self._send_json({"ok": False, "error": str(e)}, status=500)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path in ("/api/upload", "/api/wan/upload"):
                filename = urllib.parse.unquote(self.headers.get("X-Filename", "upload.png"))
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > 200 * 1024 * 1024:
                    return self._send_json({"ok": False, "error": "Invalid file size"}, status=400)
                data = self.rfile.read(length)
                res = comfy_client.client.upload_image(data, filename)
                if path.startswith("/api/wan/") and res.get("url", "").startswith("/api/media/"):
                    res["url"] = "/api/wan" + res["url"][4:]
                return self._send_json({"ok": True, **res})

            body = self._read_json()

            if path in ("/api/estimate", "/api/wan/estimate"):
                kind = body.get("kind") or body.get("engine") or "minimax_h3"
                return self._send_json(eta_estimator.estimator.estimate(kind, body, gpu_name=_current_gpu_name()))

            if path in ("/api/use-asset", "/api/wan/use-asset"):
                res = comfy_client.client.copy_asset_to_comfy_input(body["category"], body["rel_path"])
                if path.startswith("/api/wan/") and res.get("url", "").startswith("/api/media/"):
                    res["url"] = "/api/wan" + res["url"][4:]
                return self._send_json({"ok": True, **res})

            if path in ("/api/generate/t2i", "/api/wan/generate/t2i"):
                wf = workflows.build_qwen_t2i_workflow(
                    positive_prompt=body.get("prompt", ""),
                    negative_prompt=body.get("negative_prompt", ""),
                    width=int(body.get("width", 896)),
                    height=int(body.get("height", 1152)),
                    use_lightning=bool(body.get("use_lightning", True)),
                    steps=body.get("steps"),
                    cfg=body.get("cfg"),
                    shift=float(body.get("shift", 3.1)),
                    seed=body.get("seed"),
                    batch_size=int(body.get("batch_size", 1)),
                    loras=body.get("loras", []),
                    filename_prefix=body.get("filename_prefix", "qwen/Qwen_T2I"),
                )
                if body.get("dry_run"):
                    return self._send_json({"ok": True, "workflow": wf})
                missing = downloader.downloader.missing_pack_files("qwen_image", include_optional=False)
                if missing:
                    tasks = downloader.downloader.start_pack_download("qwen_image", include_optional=False)
                    names = [f["filename"] for f in missing]
                    return self._send_json(
                        {
                            "ok": False,
                            "auto_downloading": True,
                            "pack_id": "qwen_image",
                            "missing_files": names,
                            "tasks": tasks,
                            "error": f"Qwen-Image 底模开机时未预载，已自动在后台补拉（{len(names)} 个文件），请在右上角「执行中」查看下载进度，完成后再点生成。",
                        },
                        status=200,
                    )
                res = comfy_client.client.queue_prompt(wf)
                if res.get("ok") and res.get("prompt_id"):
                    res["job_id"] = res["prompt_id"]
                    p_short = (body.get("prompt") or "").strip().replace("\n", " ")[:48]
                    t2i_summary = f"[文生图] {p_short or 'Qwen-Image'}"
                    t2i_detail = {
                        "tag": "文生图",
                        "summary": t2i_summary,
                        "inputs": [],
                        "params": f"{int(body.get('width', 896))}×{int(body.get('height', 1152))} · {'4步加速' if body.get('use_lightning', True) else '标准采样'}",
                        "prompt": (body.get("prompt") or "").strip()[:180],
                    }
                    gpu_name = _current_gpu_name()
                    t2i_est_params = {
                        "width": int(body.get("width", 896)),
                        "height": int(body.get("height", 1152)),
                        "use_lightning": bool(body.get("use_lightning", True)),
                        "steps": body.get("steps"),
                        "batch_size": int(body.get("batch_size", 1)),
                    }
                    t2i_est = eta_estimator.estimator.estimate("qwen_t2i", t2i_est_params, gpu_name=gpu_name)
                    res["est_sec"] = t2i_est["est_sec"]
                    res["est_text"] = t2i_est["est_text"]
                    wan_jobs.tracker.register_generation(
                        res["prompt_id"], "qwen_t2i", "Qwen_T2I.png", engine="Qwen-Image",
                        summary=t2i_summary, detail=t2i_detail,
                        workflow=wf, est_sec=t2i_est["est_sec"], est_params=t2i_est_params, gpu_name=gpu_name,
                    )
                res["workflow"] = wf
                return self._send_json(res, status=200 if res.get("ok") else 502)

            if path in ("/api/generate/edit", "/api/wan/generate/edit"):
                image1 = (body.get("image1") or "").strip()
                if not image1:
                    return self._send_json({"ok": False, "error": "请先提供主参考图 image1"}, status=400)
                wf = workflows.build_qwen_edit_workflow(
                    image1=image1,
                    image2=(body.get("image2") or "").strip() or None,
                    image3=(body.get("image3") or "").strip() or None,
                    positive_prompt=body.get("prompt", ""),
                    negative_prompt=body.get("negative_prompt", ""),
                    width=int(body.get("width", 896)),
                    height=int(body.get("height", 1152)),
                    use_lightning=bool(body.get("use_lightning", True)),
                    steps=body.get("steps"),
                    cfg=body.get("cfg"),
                    shift=float(body.get("shift", 3.0)),
                    seed=body.get("seed"),
                    loras=body.get("loras", []),
                    filename_prefix=body.get("filename_prefix", "qwen_edit/Qwen_Edit"),
                    auto_face_lock=bool(body.get("auto_face_lock", False)),
                    preserve_makeup=bool(body.get("preserve_makeup", False)),
                    makeup_ref_slot=int(body["makeup_ref_slot"]) if body.get("makeup_ref_slot") in (1, 2, 3, "1", "2", "3") else None,
                    makeup_prompt=body.get("makeup_prompt", ""),
                )
                if body.get("dry_run"):
                    return self._send_json({"ok": True, "workflow": wf})
                missing = downloader.downloader.missing_pack_files("qwen_image_edit", include_optional=False)
                if missing:
                    tasks = downloader.downloader.start_pack_download("qwen_image_edit", include_optional=False)
                    names = [f["filename"] for f in missing]
                    return self._send_json(
                        {
                            "ok": False,
                            "auto_downloading": True,
                            "pack_id": "qwen_image_edit",
                            "missing_files": names,
                            "tasks": tasks,
                            "error": f"Qwen-Image-Edit 底模开机时未预载，已自动在后台补拉（{len(names)} 个文件），请在右上角「执行中」查看下载进度，完成后再点生成。",
                        },
                        status=200,
                    )
                res = comfy_client.client.queue_prompt(wf)
                if res.get("ok") and res.get("prompt_id"):
                    res["job_id"] = res["prompt_id"]
                    imgs = [x for x in (image1, (body.get("image2") or "").strip(), (body.get("image3") or "").strip()) if x]
                    img_bases = [Path(x).name for x in imgs]
                    edit_summary = f"[修图] {' + '.join(img_bases)}"
                    flags = []
                    if body.get("use_lightning", True):
                        flags.append("4步加速")
                    if body.get("auto_face_lock"):
                        flags.append("自动BFS锁脸")
                    if body.get("preserve_makeup"):
                        flags.append("3D妆容复刻")
                    edit_detail = {
                        "tag": "修图",
                        "summary": edit_summary,
                        "inputs": [{"label": f"图{i+1}", "value": b} for i, b in enumerate(img_bases)],
                        "params": f"{int(body.get('width', 896))}×{int(body.get('height', 1152))}" + (f" · {' / '.join(flags)}" if flags else ""),
                        "prompt": (body.get("prompt") or "").strip()[:180],
                    }
                    gpu_name = _current_gpu_name()
                    edit_est_params = {
                        "width": int(body.get("width", 896)),
                        "height": int(body.get("height", 1152)),
                        "use_lightning": bool(body.get("use_lightning", True)),
                        "steps": body.get("steps"),
                        "auto_face_lock": bool(body.get("auto_face_lock", False)),
                        "preserve_makeup": bool(body.get("preserve_makeup", False)),
                    }
                    edit_est = eta_estimator.estimator.estimate("qwen_edit", edit_est_params, gpu_name=gpu_name)
                    res["est_sec"] = edit_est["est_sec"]
                    res["est_text"] = edit_est["est_text"]
                    wan_jobs.tracker.register_generation(
                        res["prompt_id"], "qwen_edit", "Qwen_Edit.png", engine="Qwen-Image-Edit",
                        summary=edit_summary, detail=edit_detail,
                        workflow=wf, est_sec=edit_est["est_sec"], est_params=edit_est_params, gpu_name=gpu_name,
                    )
                res["workflow"] = wf
                return self._send_json(res, status=200 if res.get("ok") else 502)

            if path in ("/api/generate/i2v", "/api/wan/generate/i2v"):
                start_image = body.get("start_image", "").strip()
                if not start_image:
                    return self._send_json({"ok": False, "error": "请先上传或选择首帧参考图"}, status=400)
                end_image = (body.get("end_image") or "").strip() or None
                wf = workflows.build_wan22_i2v_workflow(
                    start_image=start_image,
                    end_image=end_image,
                    positive_prompt=body.get("prompt", ""),
                    negative_prompt=body.get("negative_prompt", ""),
                    width=int(body.get("width", 832)),
                    height=int(body.get("height", 480)),
                    length=int(body.get("length", 81)),
                    fps=int(body.get("fps", 16)),
                    use_lightning=bool(body.get("use_lightning", True)),
                    steps=body.get("steps"),
                    cfg=body.get("cfg"),
                    shift=float(body.get("shift", 5.0)),
                    seed=body.get("seed"),
                    loras=body.get("loras", []),
                    filename_prefix=body.get("filename_prefix", "wan22/Wan22_FLF2V" if end_image else "wan22/Wan22_I2V"),
                )
                if body.get("dry_run"):
                    return self._send_json({"ok": True, "workflow": wf})
                missing = downloader.downloader.missing_pack_files("wan22_i2v", include_optional=False)
                if missing:
                    tasks = downloader.downloader.start_pack_download("wan22_i2v", include_optional=False)
                    names = [f["filename"] for f in missing]
                    return self._send_json(
                        {
                            "ok": False,
                            "auto_downloading": True,
                            "pack_id": "wan22_i2v",
                            "missing_files": names,
                            "tasks": tasks,
                            "error": f"Wan 2.2 视频底模开机时未预载，已自动在后台补拉（{len(names)} 个文件），请在右上角「执行中」查看下载进度，完成后再点生成。",
                        },
                        status=200,
                    )
                res = comfy_client.client.queue_prompt(wf)
                if res.get("ok") and res.get("prompt_id"):
                    res["job_id"] = res["prompt_id"]
                    kind = "wan_flf2v" if end_image else "wan_i2v"
                    fname = "Wan22_FLF2V.mp4" if end_image else "Wan22_I2V.mp4"
                    s_name = Path(start_image).name
                    e_name = Path(end_image).name if end_image else ""
                    i2v_tag = "首尾帧" if end_image else "图生视频"
                    i2v_summary = f"[{i2v_tag}] {s_name} -> {e_name}" if end_image else f"[{i2v_tag}] {s_name}"
                    i2v_inputs = [{"label": "首帧", "value": s_name}] + ([{"label": "尾帧", "value": e_name}] if end_image else [])
                    i2v_detail = {
                        "tag": i2v_tag,
                        "summary": i2v_summary,
                        "inputs": i2v_inputs,
                        "params": f"{int(body.get('width', 832))}×{int(body.get('height', 480))} · {int(body.get('length', 81))}帧 · {'4步加速' if body.get('use_lightning', True) else '标准采样'}",
                        "prompt": (body.get("prompt") or "").strip()[:180],
                    }
                    gpu_name = _current_gpu_name()
                    i2v_est_params = {
                        "width": int(body.get("width", 832)),
                        "height": int(body.get("height", 480)),
                        "length": int(body.get("length", 81)),
                        "use_lightning": bool(body.get("use_lightning", True)),
                        "steps": body.get("steps"),
                    }
                    i2v_est = eta_estimator.estimator.estimate(kind, i2v_est_params, gpu_name=gpu_name)
                    res["est_sec"] = i2v_est["est_sec"]
                    res["est_text"] = i2v_est["est_text"]
                    wan_jobs.tracker.register_generation(
                        res["prompt_id"], kind, fname, engine="Wan 2.2",
                        summary=i2v_summary, detail=i2v_detail,
                        workflow=wf, est_sec=i2v_est["est_sec"], est_params=i2v_est_params, gpu_name=gpu_name,
                    )
                res["workflow"] = wf
                return self._send_json(res, status=200 if res.get("ok") else 502)

            if path in ("/api/generate/animate", "/api/wan/generate/animate", "/api/wan/generate/scail2", "/api/wan/generate/minimax-h3"):
                ref_img = (body.get("reference_image") or "").strip()
                drv_vid = (body.get("driving_video") or "").strip()
                if not ref_img or not drv_vid:
                    return self._send_json({"ok": False, "error": "请先提供人物参考图 (reference_image) 与舞蹈驱动视频 (driving_video)"}, status=400)

                raw_engine = (body.get("engine") or "").strip().lower()
                if path.endswith("/scail2"):
                    engine = "scail2"
                elif path.endswith("/minimax-h3"):
                    engine = "minimax_h3"
                elif raw_engine in ("scail2", "minimax_h3", "h3", "wan22_animate"):
                    engine = "minimax_h3" if raw_engine == "h3" else raw_engine
                else:
                    # Default to MiniMax-H3 (2026 flagship); fall back only if another pack is installed and h3 is not
                    has_h3 = len(downloader.downloader.missing_pack_files("minimax_h3", include_optional=False)) == 0
                    has_scail2 = len(downloader.downloader.missing_pack_files("scail2", include_optional=False)) == 0
                    has_legacy = len(downloader.downloader.missing_pack_files("wan22_animate", include_optional=False)) == 0
                    if has_h3:
                        engine = "minimax_h3"
                    elif has_scail2:
                        engine = "scail2"
                    elif has_legacy:
                        engine = "wan22_animate"
                    else:
                        engine = "minimax_h3"

                raw_dur = body.get("duration_sec")
                dur_sec_val = None
                if raw_dur is not None and str(raw_dur).strip() != "":
                    try:
                        dur_sec_val = float(raw_dur)
                    except (TypeError, ValueError):
                        dur_sec_val = None

                dry_run = bool(body.get("dry_run"))
                if engine == "minimax_h3":
                    target_fps = 24
                    actual_vid, src_frames = (drv_vid, body.get("source_frame_count")) if dry_run else _prepare_animate_driving_video(drv_vid, target_fps=target_fps)
                    if dur_sec_val is not None:
                        if dur_sec_val <= 0:
                            req_len = min(362, max(22, int(src_frames or 124)))
                        else:
                            req_len = min(362, max(22, int(round(dur_sec_val * target_fps))))
                    else:
                        req_len = int(body.get("length", 0) or 0)
                        if req_len <= 0:
                            req_len = min(362, max(22, int(src_frames or 124)))
                    extra_refs = body.get("extra_reference_images") or []
                    if isinstance(extra_refs, str):
                        extra_refs = [x.strip() for x in extra_refs.split(",") if x.strip()]
                    wf = workflows.build_minimax_h3_ref2va_workflow(
                        reference_image=ref_img,
                        driving_video=actual_vid,
                        positive_prompt=body.get("prompt", ""),
                        width=int(body.get("width", 576)),
                        height=int(body.get("height", 1024)),
                        length=req_len,
                        use_turbo=bool(body.get("use_lightning", True)),
                        steps=body.get("steps"),
                        shift_video=float(body.get("shift_video", 6.0)),
                        shift_audio=float(body.get("shift_audio", 3.0)),
                        keep_original_audio=bool(body.get("keep_audio", True)),
                        use_context_windows=body.get("use_context_windows"),
                        seed=body.get("seed"),
                        loras=body.get("loras", []),
                        filename_prefix=body.get("filename_prefix", "minimax_h3/MiniMax_H3_Dance"),
                        extra_reference_images=extra_refs,
                        mode=body.get("mode", "character_swap"),
                        use_charswap_lora=bool(body.get("use_charswap_lora", False)),
                    )
                    pack_id = "minimax_h3"
                    job_kind = "minimax_h3"
                    job_fname = "MiniMax_H3_Dance.mp4"
                    job_engine = "MiniMax-H3"
                elif engine == "scail2":
                    target_fps = int(body.get("fps", 16))
                    actual_vid, src_frames = (drv_vid, body.get("source_frame_count")) if dry_run else _prepare_animate_driving_video(drv_vid, target_fps=target_fps)
                    scail_len = (0 if dur_sec_val <= 0 else int(round(dur_sec_val * target_fps))) if dur_sec_val is not None else int(body.get("length", 81))
                    qpreset = (body.get("quality_preset") or ("sweetspot" if bool(body.get("use_lightning", True)) else "hq")).strip().lower()
                    wf = workflows.build_scail2_workflow(
                        reference_image=ref_img,
                        driving_video=actual_vid,
                        positive_prompt=body.get("prompt", ""),
                        negative_prompt=body.get("negative_prompt", ""),
                        width=int(body.get("width", 576)),
                        height=int(body.get("height", 1024)),
                        length=scail_len,
                        fps=target_fps,
                        quality_preset=qpreset,
                        replacement_mode=bool(body.get("replacement_mode", True)),
                        keep_audio=bool(body.get("keep_audio", True)),
                        steps=body.get("steps"),
                        cfg=body.get("cfg"),
                        shift=float(body.get("shift", 5.0)),
                        seed=body.get("seed"),
                        loras=body.get("loras", []),
                        filename_prefix=body.get("filename_prefix", "scail2/SCAIL2_Dance"),
                        source_frame_count=src_frames,
                    )
                    pack_id = "scail2"
                    job_kind = "scail2_animate"
                    job_fname = "SCAIL2_Dance.mp4"
                    job_engine = "SCAIL-2"
                else:
                    target_fps = int(body.get("fps", 16))
                    actual_vid, src_frames = (drv_vid, body.get("source_frame_count")) if dry_run else _prepare_animate_driving_video(drv_vid, target_fps=target_fps)
                    wan_len = (0 if dur_sec_val <= 0 else int(round(dur_sec_val * target_fps))) if dur_sec_val is not None else int(body.get("length", 77))
                    wf = workflows.build_wan22_animate_workflow(
                        reference_image=ref_img,
                        driving_video=actual_vid,
                        positive_prompt=body.get("prompt", ""),
                        negative_prompt=body.get("negative_prompt", ""),
                        width=int(body.get("width", 480)),
                        height=int(body.get("height", 832)),
                        length=wan_len,
                        fps=target_fps,
                        use_lightning=bool(body.get("use_lightning", True)),
                        use_relight=bool(body.get("use_relight", False)),
                        keep_audio=bool(body.get("keep_audio", True)),
                        steps=body.get("steps"),
                        cfg=body.get("cfg"),
                        shift=float(body.get("shift", 8.0)),
                        seed=body.get("seed"),
                        loras=body.get("loras", []),
                        filename_prefix=body.get("filename_prefix", "wan22_animate/Wan22_Animate"),
                        source_frame_count=src_frames,
                    )
                    pack_id = "wan22_animate"
                    job_kind = "wan_animate"
                    job_fname = "Wan22_Animate.mp4"
                    job_engine = "Wan 2.2 Animate"

                if dry_run:
                    return self._send_json({"ok": True, "engine": engine, "workflow": wf})
                missing = downloader.downloader.missing_pack_files(pack_id, include_optional=False)
                if missing:
                    tasks = downloader.downloader.start_pack_download(pack_id, include_optional=False)
                    names = [f["filename"] for f in missing]
                    return self._send_json(
                        {
                            "ok": False,
                            "auto_downloading": True,
                            "pack_id": pack_id,
                            "missing_files": names,
                            "tasks": tasks,
                            "error": f"{job_engine} 底模开机时未预载，已自动在后台补拉（{len(names)} 个文件），请在右上角「执行中」查看下载进度，完成后再点生成。",
                        },
                        status=200,
                    )
                res = comfy_client.client.queue_prompt(wf)
                if res.get("ok") and res.get("prompt_id"):
                    res["job_id"] = res["prompt_id"]
                    ref_base = Path(ref_img).name
                    vid_base = Path(drv_vid).name
                    h3_mode = (body.get("mode") or "character_swap").strip().lower()
                    if engine == "minimax_h3" and h3_mode == "outfit_tryon":
                        anim_tag = "换装"
                        extra_cnt = len(body.get("extra_reference_images") or []) if isinstance(body.get("extra_reference_images"), list) else 0
                        ref_label = f"{ref_base} (+{extra_cnt}图)" if extra_cnt > 0 else ref_base
                    else:
                        anim_tag = "迁移"
                        ref_label = ref_base
                    anim_summary = f"[{anim_tag}] {ref_label} -> {vid_base}"
                    anim_inputs = [
                        {"label": "服装图" if anim_tag == "换装" else "参考图", "value": ref_label},
                        {"label": "参考视频", "value": vid_base},
                    ]
                    if engine == "minimax_h3" and h3_mode == "outfit_tryon" and isinstance(body.get("extra_reference_images"), list):
                        ex_names = [Path(x).name for x in body.get("extra_reference_images") if isinstance(x, str) and x.strip()]
                        if ex_names:
                            anim_inputs[0]["value"] = ", ".join([ref_base] + ex_names)
                    dur_label = f"{dur_sec_val:g}s" if (dur_sec_val is not None and dur_sec_val > 0) else "跟随原视频"
                    p_parts = [f"{int(body.get('width', 576))}×{int(body.get('height', 1024))}", dur_label]
                    if engine == "minimax_h3":
                        p_parts.append("8步Turbo" if body.get("use_lightning", True) else "20步")
                        if h3_mode != "outfit_tryon" and body.get("use_charswap_lora"):
                            p_parts.append("CharSwap V1.5")
                    if body.get("keep_audio", True):
                        p_parts.append("原声")
                    anim_detail = {
                        "tag": anim_tag,
                        "summary": anim_summary,
                        "inputs": anim_inputs,
                        "params": " · ".join(p_parts),
                        "prompt": (body.get("prompt") or "").strip()[:180],
                    }
                    gpu_name = _current_gpu_name()
                    anim_est_params = {
                        "width": int(body.get("width", 576)),
                        "height": int(body.get("height", 1024)),
                        "duration_sec": dur_sec_val,
                        "length": req_len if engine == "minimax_h3" else int(body.get("length", 81)),
                        "use_lightning": bool(body.get("use_lightning", True)),
                        "steps": body.get("steps"),
                    }
                    anim_est = eta_estimator.estimator.estimate(job_kind, anim_est_params, gpu_name=gpu_name)
                    res["est_sec"] = anim_est["est_sec"]
                    res["est_text"] = anim_est["est_text"]
                    wan_jobs.tracker.register_generation(
                        res["prompt_id"], job_kind, job_fname, engine=job_engine,
                        summary=anim_summary, detail=anim_detail,
                        workflow=wf, est_sec=anim_est["est_sec"], est_params=anim_est_params, gpu_name=gpu_name,
                    )
                res["workflow"] = wf
                return self._send_json(res, status=200 if res.get("ok") else 502)

            if path == "/api/wan/lora/inspect":
                info = lora_inspector.inspect_lora_url(
                    url=body.get("url", ""),
                    target_model=body.get("target_model", "wan22_i2v"),
                    civitai_token=body.get("civitai_token", ""),
                )
                return self._send_json(info)

            if path == "/api/wan/lora/download":
                files = body.get("files") or []
                meta = body.get("meta") or {}
                token = body.get("civitai_token", "")
                if not files:
                    return self._send_json({"ok": False, "error": "files 不能为空"}, status=400)
                started = []
                meta_entries = {}
                high_name = next((f.get("name", "") for f in files if f.get("role") == "high"), "")
                low_name = next((f.get("name", "") for f in files if f.get("role") == "low"), "")
                for f in files:
                    furl = (f.get("url") or "").strip()
                    fname = (f.get("name") or "").strip()
                    if not furl:
                        continue
                    t = downloader.downloader.start_download(
                        url=furl, subdir="loras", filename=fname, civitai_token=token
                    )
                    started.append(t)
                    role = f.get("role") or "single"
                    pair = low_name if role == "high" else (high_name if role == "low" else "")
                    meta_entries[t["filename"]] = {
                        "base_model": meta.get("base_model", ""),
                        "role": role,
                        "pair_name": pair,
                        "trigger_words": meta.get("trigger_words") or [],
                        "source_url": meta.get("source_url") or furl,
                    }
                if meta_entries:
                    lora_inspector.save_lora_meta_entries(meta_entries)
                return self._send_json(
                    {"ok": True, "task_id": f"dl-{started[0]['id']}" if started else "", "tasks": started}
                )

            if path == "/api/wan/jobs/cancel":
                jid = str(body.get("job_id") or "").strip()
                if not jid:
                    res = comfy_client.client.interrupt()
                    return self._send_json({"ok": True, "action": "interrupted", "message": "已请求中止当前 AI 任务", "comfy": res})
                local_st = wan_jobs.tracker.get_job_status_local(jid)
                if local_st in ("done", "failed", "cancelled"):
                    return self._send_json({"ok": True, "action": "noop", "message": f"任务 {jid[:8]} 已结束"})
                live_st = comfy_client.client.get_job_status(jid).get("state")
                if live_st == "queued" or (local_st == "pending" and live_st != "running"):
                    res = comfy_client.client.delete_queued_prompt(jid)
                    wan_jobs.tracker.mark_cancelled(jid, progress_text="已取消排队")
                    return self._send_json(
                        {"ok": True, "action": "deleted_from_queue", "message": f"已取消排队任务 {jid[:8]}", "comfy": res}
                    )
                if live_st in ("completed", "error"):
                    return self._send_json({"ok": True, "action": "noop", "message": f"任务 {jid[:8]} 已结束"})
                res = comfy_client.client.interrupt()
                wan_jobs.tracker.mark_cancelled(jid, progress_text="已中止")
                return self._send_json(
                    {"ok": True, "action": "interrupted", "message": f"已中止执行中任务 {jid[:8]}", "comfy": res}
                )

            if path == "/api/wan/jobs/cancel-pending":
                comfy_res = comfy_client.client.clear_pending_queue()
                cnt = wan_jobs.tracker.cancel_all_pending()
                return self._send_json({"ok": True, "cancelled": cnt, "comfy": comfy_res})

            if path == "/api/wan/jobs/clear-finished":
                cleared = wan_jobs.tracker.clear_finished()
                return self._send_json({"ok": True, "cleared": cleared})

            if path == "/api/generate/custom":
                wf = body.get("workflow")
                if not isinstance(wf, dict):
                    return self._send_json({"ok": False, "error": "workflow 必须是 ComfyUI API JSON 对象"}, status=400)
                res = comfy_client.client.queue_prompt(wf)
                return self._send_json(res, status=200 if res.get("ok") else 502)

            if path == "/api/interrupt":
                return self._send_json(comfy_client.client.interrupt())

            if path == "/api/assets/folder":
                folder = assets.create_folder(body.get("category", "outputs"), body.get("name", ""))
                return self._send_json({"ok": True, "folder": folder})

            if path == "/api/assets/delete":
                assets.delete_asset(body["category"], body["rel_path"])
                return self._send_json({"ok": True})

            if path == "/api/assets/move":
                rel = assets.move_asset(body["category"], body["rel_path"], body.get("target_folder", ""))
                return self._send_json({"ok": True, "rel_path": rel})

            if path == "/api/assets/rename":
                rel = assets.rename_asset(body["category"], body["rel_path"], body["new_name"])
                return self._send_json({"ok": True, "rel_path": rel})

            if path == "/api/models/download":
                task = downloader.downloader.start_download(
                    url=body.get("url", ""),
                    subdir=body.get("subdir", "loras"),
                    filename=body.get("filename", ""),
                    civitai_token=body.get("civitai_token", ""),
                )
                return self._send_json({"ok": True, "task": task})

            if path in ("/api/models/download-pack", "/api/wan/models/download-pack"):
                tasks = downloader.downloader.start_pack_download(body.get("pack_id", ""))
                return self._send_json({"ok": True, "tasks": tasks})

            if path in ("/api/models/delete", "/api/wan/models/delete"):
                subdir = (body.get("subdir") or "").strip()
                fname = Path((body.get("filename") or "").strip()).name
                if subdir not in downloader.ALLOWED_SUBDIRS or not fname:
                    return self._send_json({"ok": False, "error": "Invalid subdir or filename"}, status=400)
                target = (config.MODELS_DIR / subdir / fname).resolve()
                base = (config.MODELS_DIR / subdir).resolve()
                if not str(target).startswith(str(base) + os.sep) or not target.is_file():
                    return self._send_json({"ok": False, "error": "Model file not found"}, status=404)
                freed_mb = round(target.stat().st_size / (1024 * 1024), 1)
                target.unlink()
                return self._send_json({"ok": True, "deleted": f"{subdir}/{fname}", "freed_mb": freed_mb})

            return self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

        except Exception as e:
            return self._send_json({"ok": False, "error": str(e)}, status=400)


def main():
    telemetry.monitor.start()
    ws_listener.start()
    server = ThreadingHTTPServer((config.STUDIO_HOST, config.STUDIO_PORT), WanStudioHandler)
    print(f"[Wan Studio] Listening on http://{config.STUDIO_HOST}:{config.STUDIO_PORT}", flush=True)
    print(f"[Wan Studio] ComfyUI API: {config.COMFYUI_API_URL} | Public Canvas: {config.COMFYUI_PUBLIC_URL}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
