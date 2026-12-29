"""Unified job tracker for /api/wan/jobs (generation + LoRA download jobs) with live ComfyUI WS ETA."""
import threading
import time
from typing import Any, Dict, List, Optional, Set

from . import comfy_client, downloader, eta_estimator, telemetry

SAMPLER_CLASS_TYPES = frozenset({
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
})

DECODE_CLASS_TYPES = frozenset({
    "VAEDecode",
    "VAEDecodeTiled",
    "VAEDecodeAudio",
    "CreateVideo",
    "SaveVideo",
    "SaveImage",
    "VHS_VideoCombine",
})


def _extract_workflow_nodes(workflow: Optional[Dict[str, Any]]):
    sampler_nodes: List[str] = []
    decode_nodes: Set[str] = set()
    if not isinstance(workflow, dict):
        return sampler_nodes, decode_nodes
    for nid, node in workflow.items():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type") or "")
        if ctype in SAMPLER_CLASS_TYPES:
            sampler_nodes.append(str(nid))
        elif ctype in DECODE_CLASS_TYPES:
            decode_nodes.add(str(nid))
    return sampler_nodes, decode_nodes


class WanJobTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._active_prompt_id: Optional[str] = None

    def register_generation(
        self,
        prompt_id: str,
        kind: str,
        filename: str,
        engine: str = "Wan 2.2",
        summary: str = "",
        detail: Dict[str, Any] = None,
        workflow: Optional[Dict[str, Any]] = None,
        est_sec: Optional[float] = None,
        est_params: Optional[Dict[str, Any]] = None,
        gpu_name: str = "",
    ):
        now = time.time()
        sampler_nodes, decode_nodes = _extract_workflow_nodes(workflow)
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
                # Real-time WebSocket progress & ETA tracking
                "est_sec": float(est_sec) if est_sec else None,
                "est_params": dict(est_params) if isinstance(est_params, dict) else None,
                "gpu_name": gpu_name or "",
                "calibrated_recorded": False,
                "sampler_nodes": set(sampler_nodes),
                "decode_nodes": set(decode_nodes),
                "completed_samplers": set(),
                "pass_total": max(1, len(sampler_nodes)),
                "pass_current": 0,
                "step_current": 0,
                "step_total": 0,
                "phase": "queued",  # queued | loading | sampling | decoding | done | failed | cancelled
                "current_node": "",
                "sampler_started_at": None,
                "decode_started_at": None,
                "step_times": {},
            }

    def get_job_status_local(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return str(job["status"]) if job else None

    def mark_cancelled(self, job_id: str, progress_text: str = "已取消"):
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                job["status"] = "cancelled"
                job["phase"] = "cancelled"
                job["progress"] = progress_text
                job["finished_at"] = time.time()

    def cancel_all_pending(self) -> int:
        now = time.time()
        cnt = 0
        with self._lock:
            for job in self._jobs.values():
                if job.get("status") == "pending":
                    job["status"] = "cancelled"
                    job["phase"] = "cancelled"
                    job["progress"] = "已批量取消"
                    job["finished_at"] = now
                    cnt += 1
        return cnt

    def on_comfy_event(self, msg: Dict[str, Any]) -> None:
        """Ingest real-time ComfyUI WebSocket events (execution_start / executing / progress / progress_state)."""
        ev_type = msg.get("type")
        data = msg.get("data")
        if not isinstance(data, dict):
            return
        now = time.time()

        with self._lock:
            pid = data.get("prompt_id") or self._active_prompt_id
            if ev_type == "execution_start":
                if data.get("prompt_id"):
                    pid = str(data["prompt_id"])
                    self._active_prompt_id = pid
                job = self._jobs.get(pid) if pid else None
                if job and job["status"] not in ("done", "failed", "cancelled"):
                    job["status"] = "running"
                    job["started_at"] = job["started_at"] or now
                    job["phase"] = "loading"
                    job["pct"] = max(job["pct"], 5)
                return

            if ev_type == "executing":
                if data.get("prompt_id"):
                    pid = str(data["prompt_id"])
                    self._active_prompt_id = pid
                node = data.get("node")
                job = self._jobs.get(pid) if pid else None
                if node is None:
                    # Execution finished for this prompt
                    if self._active_prompt_id == pid:
                        self._active_prompt_id = None
                    if job and job["status"] == "running":
                        job["pct"] = max(job["pct"], 98)
                    return

                node_s = str(node)
                if not job or job["status"] in ("done", "failed", "cancelled"):
                    return
                job["status"] = "running"
                job["started_at"] = job["started_at"] or now
                prev_node = job.get("current_node", "")
                if prev_node and prev_node != node_s and prev_node in job["sampler_nodes"]:
                    job["completed_samplers"].add(prev_node)
                job["current_node"] = node_s

                if node_s in job["sampler_nodes"]:
                    job["phase"] = "sampling"
                    job["pass_current"] = min(job["pass_total"], len(job["completed_samplers"]) + 1)
                    if prev_node != node_s:
                        job["sampler_started_at"] = now
                        job["step_times"] = {}
                        job["step_current"] = 0
                        job["step_total"] = 0
                    base_pct = int(round(10 + 82 * (len(job["completed_samplers"]) / max(1, job["pass_total"]))))
                    job["pct"] = max(job["pct"], base_pct)
                elif node_s in job["decode_nodes"]:
                    job["phase"] = "decoding"
                    if not job.get("decode_started_at"):
                        job["decode_started_at"] = now
                    job["pct"] = max(job["pct"], 93)
                else:
                    if job["phase"] in ("queued", "loading"):
                        job["phase"] = "loading"
                        job["pct"] = max(job["pct"], 8)
                return

            if ev_type == "progress":
                job = self._jobs.get(pid) if pid else None
                if not job or job["status"] in ("done", "failed", "cancelled"):
                    return
                node_s = str(data.get("node") or job.get("current_node") or "")
                # Ignore progress ticks from non-sampler nodes (e.g. DWPreprocessor / VAEDecodeTiled)
                if job["sampler_nodes"] and node_s and node_s not in job["sampler_nodes"]:
                    return
                val = int(data.get("value") or 0)
                mx = int(data.get("max") or 0)
                if mx <= 0:
                    return
                self._apply_step_progress(job, val, mx, now)
                return

            if ev_type == "progress_state":
                # Newer ComfyUI broadcasts full node progress map
                nodes_map = data.get("nodes")
                job = self._jobs.get(pid) if pid else None
                if not job or not isinstance(nodes_map, dict) or job["status"] in ("done", "failed", "cancelled"):
                    return
                for nid, info in nodes_map.items():
                    if not isinstance(info, dict):
                        continue
                    nid_s = str(nid)
                    if job["sampler_nodes"] and nid_s not in job["sampler_nodes"]:
                        continue
                    if info.get("state") == "running":
                        val = int(info.get("value") or 0)
                        mx = int(info.get("max") or 0)
                        if mx > 0:
                            if job.get("current_node") != nid_s:
                                prev_n = job.get("current_node", "")
                                if prev_n and prev_n in job["sampler_nodes"]:
                                    job["completed_samplers"].add(prev_n)
                                job["current_node"] = nid_s
                                job["sampler_started_at"] = now
                                job["step_times"] = {}
                                job["pass_current"] = min(job["pass_total"], len(job["completed_samplers"]) + 1)
                            self._apply_step_progress(job, val, mx, now)
                        break

    def _apply_step_progress(self, job: Dict[str, Any], val: int, mx: int, now: float) -> None:
        job["status"] = "running"
        job["started_at"] = job["started_at"] or now
        job["phase"] = "sampling"
        if job["pass_current"] <= 0:
            job["pass_current"] = min(job["pass_total"], len(job["completed_samplers"]) + 1)
        if not job.get("sampler_started_at"):
            job["sampler_started_at"] = now
        # Reset step_times if step counter restarted for a new pass
        if val < job["step_current"]:
            job["step_times"] = {}
        job["step_current"] = val
        job["step_total"] = mx
        if val > 0 and val not in job["step_times"]:
            job["step_times"][val] = now
        pass_frac = (len(job["completed_samplers"]) + min(1.0, val / float(mx))) / max(1, job["pass_total"])
        job["pct"] = max(job["pct"], min(92, int(round(10 + 82 * pass_frac))))

    def _compute_live_eta_and_label(self, job: Dict[str, Any], now: float):
        """Compute dynamic remaining seconds and clean progress string for running jobs."""
        status = job["status"]
        if status != "running":
            return None, job["progress"]

        phase = job.get("phase") or "loading"
        est_sec = job.get("est_sec")
        started_at = job.get("started_at") or job["created_at"]
        elapsed = max(0.0, now - started_at)
        is_video = job["kind"] not in ("qwen_t2i", "qwen_edit")
        tail_sec = max(4.0, min(45.0, (est_sec or 60.0) * (0.06 if is_video else 0.08)))

        step_cur = int(job.get("step_current") or 0)
        step_tot = int(job.get("step_total") or 0)
        pass_cur = max(1, int(job.get("pass_current") or 1))
        pass_tot = max(1, int(job.get("pass_total") or 1))
        step_times: Dict[int, float] = job.get("step_times") or {}

        eta_sec: Optional[int] = None

        if phase == "decoding":
            dec_elapsed = max(0.0, now - (job.get("decode_started_at") or now))
            rem = max(2.0, tail_sec - dec_elapsed)
            eta_sec = int(round(rem))
            label = f"解码封装中 · 剩余约 {eta_estimator.format_eta_compact(eta_sec)}"
            return eta_sec, label

        if phase == "sampling" and step_tot > 0:
            rem_in_pass = max(0, step_tot - step_cur)
            rem_passes = max(0, pass_tot - pass_cur)
            rem_steps_total = rem_in_pass + rem_passes * step_tot

            if step_cur >= 2 and 1 in step_times and step_cur in step_times:
                # Steady-state measured speed (excludes step-1 warmup/model-load overhead)
                avg_step = max(0.15, (step_times[step_cur] - step_times[1]) / float(step_cur - 1))
                since_last = min(avg_step * 0.85, max(0.0, now - step_times[step_cur]))
                rem_sampling = max(0.0, avg_step * rem_steps_total - since_last)
                eta_sec = max(1, int(round(rem_sampling + tail_sec)))
            elif step_cur == 1 and 1 in step_times and job.get("sampler_started_at"):
                s1 = max(0.3, step_times[1] - job["sampler_started_at"])
                since_last = min(s1 * 0.85, max(0.0, now - step_times[1]))
                rem_sampling = max(0.0, s1 * rem_steps_total - since_last)
                eta_sec = max(1, int(round(rem_sampling + tail_sec)))
            elif est_sec:
                eta_sec = max(3, int(round(est_sec - elapsed)))

            eta_txt = f" · 剩余约 {eta_estimator.format_eta_compact(eta_sec)}" if eta_sec else ""
            if pass_tot > 1:
                label = f"阶段 {pass_cur}/{pass_tot} · Step {step_cur}/{step_tot}{eta_txt}"
            else:
                label = f"Step {step_cur}/{step_tot}{eta_txt}"
            return eta_sec, label

        # Loading / encoding phase (or WS hasn't received first step tick yet)
        if est_sec:
            eta_sec = max(5, int(round(est_sec - elapsed)))
            label = f"载入/编码中 · 约剩余 {eta_estimator.format_eta_compact(eta_sec)}"
            # Gently advance progress bar during initial load up to 14%
            if job["pct"] < 14 and est_sec > 0:
                job["pct"] = max(job["pct"], min(14, int(round(5 + 9 * min(1.0, elapsed / max(10.0, est_sec * 0.15))))))
            return eta_sec, label

        return None, "GPU 渲染中"

    def _refresh_gen_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        st = comfy_client.client.get_job_status(job["id"])
        state = st.get("state")
        now = time.time()
        if state == "running":
            with self._lock:
                if job["status"] not in ("done", "failed", "cancelled"):
                    job["status"] = "running"
                    if not job["started_at"]:
                        job["started_at"] = now
                    if job["phase"] == "queued":
                        job["phase"] = "loading"
                    job["pct"] = max(job["pct"], 8)
        elif state == "queued":
            with self._lock:
                if job["status"] not in ("done", "failed", "cancelled"):
                    job["status"] = "pending"
                    job["phase"] = "queued"
                    pos = st.get("queue_position", 1)
                    job["progress"] = f"排队中 (#{pos})"
        elif state == "completed":
            actual_sec = None
            est_params = None
            gpu_name = ""
            kind = job["kind"]
            with self._lock:
                job["status"] = "done"
                job["phase"] = "done"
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
                    sep = "&" if "?" in raw_url else "?"
                    job["download_url"] = f"{raw_url}{sep}download=1" if raw_url and "download=1" not in raw_url else raw_url
                    job["filename"] = rewritten_outs[0].get("filename") or job["filename"]
                if not job.get("calibrated_recorded") and job.get("est_params"):
                    job["calibrated_recorded"] = True
                    start_t = job["started_at"] or job["created_at"]
                    actual_sec = max(0.0, job["finished_at"] - start_t)
                    est_params = job["est_params"]
                    gpu_name = job.get("gpu_name") or telemetry.monitor.gpu_name
            # Record real timing outside tracker lock to auto-calibrate future estimates
            if actual_sec and est_params:
                try:
                    eta_estimator.estimator.record_actual(kind, est_params, actual_sec, gpu_name=gpu_name)
                except Exception:
                    pass
        elif state == "error":
            with self._lock:
                job["status"] = "failed"
                job["phase"] = "failed"
                job["finished_at"] = job["finished_at"] or now
                job["error"] = st.get("error") or "ComfyUI 执行异常"
                job["progress"] = job["error"][:80]
        return job

    def clear_finished(self) -> int:
        """Remove finished/failed/cancelled generation and download records from the queue list (keeps output files intact)."""
        with self._lock:
            to_del = [
                jid for jid, job in self._jobs.items()
                if job.get("status") in ("done", "failed", "cancelled")
            ]
            for jid in to_del:
                self._jobs.pop(jid, None)
            gen_cleared = len(to_del)
        dl_cleared = downloader.downloader.clear_finished()
        return gen_cleared + dl_cleared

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
            with self._lock:
                eta_sec, live_progress = self._compute_live_eta_and_label(job, now)
                end_t = job["finished_at"] or now
                start_t = job["started_at"] or job["created_at"]
                out.append(
                    {
                        "id": job["id"],
                        "filename": job["filename"],
                        "kind": job["kind"],
                        "status": job["status"],
                        "pct": job["pct"],
                        "progress": live_progress,
                        "elapsed": round(max(0.0, end_t - start_t), 1),
                        "est_sec": int(round(job["est_sec"])) if job.get("est_sec") else None,
                        "eta_sec": eta_sec,
                        "step_current": int(job.get("step_current") or 0),
                        "step_total": int(job.get("step_total") or 0),
                        "pass_current": int(job.get("pass_current") or 0),
                        "pass_total": int(job.get("pass_total") or 1),
                        "phase": job.get("phase") or job["status"],
                        "output_url": job["output_url"],
                        "download_url": job["download_url"],
                        "outputs": job["outputs"],
                        "error": job["error"],
                        "engine": job["engine"],
                        "summary": job.get("summary", ""),
                        "detail": job.get("detail") or {},
                        "created_at": job["created_at"],
                        "finished_at": job.get("finished_at"),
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
                    "est_sec": None,
                    "eta_sec": None,
                    "step_current": 0,
                    "step_total": 0,
                    "pass_current": 0,
                    "pass_total": 1,
                    "phase": status,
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
                    "finished_at": d.get("finished_at") if status in ("done", "failed") else None,
                }
            )

        out.sort(key=lambda x: x["created_at"], reverse=True)
        return out


tracker = WanJobTracker()
