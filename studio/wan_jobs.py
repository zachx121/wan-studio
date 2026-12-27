"""Unified job tracker for /api/wan/jobs (generation + LoRA download jobs)."""
import threading
import time
from typing import Any, Dict, List

from . import comfy_client, downloader


class WanJobTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def register_generation(
        self,
        prompt_id: str,
        kind: str,
        filename: str,
        engine: str = "Wan 2.2",
        summary: str = "",
        detail: Dict[str, Any] = None,
    ):
        now = time.time()
        with self._lock:
            self._jobs[prompt_id] = {
                "id": prompt_id,
                "kind": kind,  # "wan_i2v" | "wan_flf2v" | "qwen_t2i" | "qwen_edit" | "minimax_h3" | "scail2_animate" | "wan_animate"
                "filename": filename,
                "engine": engine,
                "summary": summary or "",
                "detail": detail or {},
                "status": "pending",
                "pct": 0,
                "progress": "已入队",
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "output_url": "",
                "download_url": "",
                "outputs": [],
                "error": "",
            }

    def mark_cancelled(self, job_id: str):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "cancelled"
                self._jobs[job_id]["progress"] = "已取消"
                self._jobs[job_id]["finished_at"] = time.time()

    def _refresh_gen_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        st = comfy_client.client.get_job_status(job["id"])
        state = st.get("state")
        now = time.time()
        if state == "running":
            job["status"] = "running"
            if not job["started_at"]:
                job["started_at"] = now
            job["pct"] = max(job["pct"], 15)
            job["progress"] = "GPU 渲染中"
        elif state == "queued":
            job["status"] = "pending"
            pos = st.get("queue_position", 1)
            job["progress"] = f"排队中 (#{pos})"
        elif state == "completed":
            job["status"] = "done"
            job["pct"] = 100
            job["progress"] = "已完成"
            job["finished_at"] = job["finished_at"] or now
            outs = st.get("outputs") or []
            rewritten_outs = []
            for item in outs:
                entry = dict(item)
                u = entry.get("url", "")
                if u.startswith("/api/media/"):
                    u = "/api/wan" + u[4:]
                elif u.startswith("/api/comfy-view"):
                    u = "/api/wan" + u[4:]
                entry["url"] = u
                rewritten_outs.append(entry)
            job["outputs"] = rewritten_outs
            if rewritten_outs:
                raw_url = rewritten_outs[0].get("url", "")
                job["output_url"] = raw_url
                job["download_url"] = raw_url
                job["filename"] = rewritten_outs[0].get("filename") or job["filename"]
        elif state == "error":
            job["status"] = "failed"
            job["finished_at"] = job["finished_at"] or now
            job["error"] = st.get("error") or "ComfyUI 执行异常"
            job["progress"] = job["error"][:80]
        return job

    def list_jobs(self) -> List[Dict[str, Any]]:
        now = time.time()
        cutoff = now - 86400  # Keep last 24h to match Roop Studio queue policy
        out: List[Dict[str, Any]] = []

        with self._lock:
            gen_list = list(self._jobs.values())

        for job in gen_list:
            if job["created_at"] < cutoff and job["status"] in ("done", "failed", "cancelled"):
                continue
            self._refresh_gen_job(job)
            end_t = job["finished_at"] or now
            start_t = job["started_at"] or job["created_at"]
            out.append(
                {
                    "id": job["id"],
                    "filename": job["filename"],
                    "kind": job["kind"],
                    "status": job["status"],
                    "pct": job["pct"],
                    "progress": job["progress"],
                    "elapsed": round(max(0.0, end_t - start_t), 1),
                    "output_url": job["output_url"],
                    "download_url": job["download_url"],
                    "outputs": job["outputs"],
                    "error": job["error"],
                    "engine": job["engine"],
                    "summary": job.get("summary", ""),
                    "detail": job.get("detail") or {},
                    "created_at": job["created_at"],
                }
            )

        # Also include LoRA / model download tasks using the same normalized schema
        dl_status_map = {
            "queued": "pending",
            "downloading": "running",
            "completed": "done",
            "error": "failed",
        }
        for d in downloader.downloader.list_tasks():
            if d["created_at"] < cutoff and d["status"] in ("completed", "error"):
                continue
            status = dl_status_map.get(d["status"], "pending")
            prog = f"{d['progress']}% ({d['speed_mbps']} MB/s)" if status == "running" else (d["error"] or status)
            dl_summary = f"[下载] {d['filename']}"
            out.append(
                {
                    "id": f"dl-{d['id']}",
                    "filename": d["filename"],
                    "kind": "lora_download",
                    "status": status,
                    "pct": int(round(d["progress"])),
                    "progress": prog,
                    "elapsed": round(max(0.0, now - d["created_at"]), 1),
                    "output_url": "",
                    "download_url": "",
                    "outputs": [],
                    "error": d["error"],
                    "engine": "LoRA Downloader",
                    "summary": dl_summary,
                    "detail": {
                        "tag": "下载",
                        "summary": dl_summary,
                        "inputs": [{"label": "文件", "value": d["filename"]}],
                        "params": f"{d.get('subdir', 'loras')} · {prog}",
                    },
                    "created_at": d["created_at"],
                }
            )

        out.sort(key=lambda x: x["created_at"], reverse=True)
        return out


tracker = WanJobTracker()
