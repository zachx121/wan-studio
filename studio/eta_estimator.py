"""Physics-based generation duration estimator with live per-GPU self-calibration."""
import math
import threading
from typing import Any, Dict, Optional, Tuple


def detect_gpu_tier(gpu_name: str) -> Tuple[str, float]:
    """
    Map GPU model name to (human_tier_label, speed_factor).
    speed_factor is runtime multiplier relative to 1.0 = G4 (RTX PRO 6000 Blackwell) / H100.
    Lower = faster; higher = slower.
    """
    name = (gpu_name or "").upper()
    if not name or "NO NVIDIA" in name:
        return ("未知 GPU", 1.5)
    if "B200" in name or "B100" in name:
        return ("B200", 0.75)
    if "H200" in name:
        return ("H200", 0.85)
    if "RTX PRO 6000" in name or "BLACKWELL" in name:
        return ("G4 (Blackwell 96GB)", 1.0)
    if "H100" in name:
        return ("H100", 1.0)
    if "5090" in name:
        return ("RTX 5090", 1.15)
    if "A100" in name:
        if "80GB" in name or "80G" in name:
            return ("A100 80GB", 1.75)
        return ("A100 40GB", 2.0)
    if "4090" in name or "L40S" in name or "L40" in name:
        return ("L40S / 4090", 1.6)
    if "L4" in name:
        return ("L4 24GB", 3.2)
    if "A10" in name or "3090" in name:
        return ("A10G / 3090", 3.0)
    if "T4" in name or "V100" in name:
        return ("T4 / V100", 5.5)
    return (gpu_name.strip()[:28], 1.5)


def format_duration_zh(sec: float) -> str:
    """Format seconds as concise Chinese duration string."""
    s = max(1, int(round(sec)))
    if s < 60:
        return f"{s} 秒"
    mins = s / 60.0
    if mins < 10.0:
        m = s // 60
        rem = s % 60
        if rem < 10:
            return f"{m} 分钟"
        return f"{m} 分 {rem} 秒"
    return f"{mins:.1f} 分钟"


def format_eta_compact(sec: Optional[float]) -> str:
    """Compact countdown format for queue rows (e.g., '45s', '1m 35s', '10m')."""
    if sec is None:
        return ""
    s = max(1, int(round(sec)))
    if s < 60:
        return f"{s}s"
    m = s // 60
    rem = s % 60
    if rem == 0 or m >= 20:
        return f"{m}m"
    return f"{m}m {rem:02d}s"


def _snap_h3_frames(duration_sec: Optional[float] = None, length: Optional[int] = None) -> int:
    if duration_sec is not None and duration_sec > 0:
        raw_len = max(22, min(362, int(round(float(duration_sec) * 24.0))))
    elif length is not None and int(length) > 0:
        raw_len = max(22, min(362, int(length)))
    else:
        raw_len = 124
    return 5 + ((raw_len - 5 + 16) // 17) * 17


class EtaEstimator:
    """Thread-safe estimator that refines predictions using completed job timings on the active GPU."""

    def __init__(self):
        self._lock = threading.Lock()
        # Per-kind multiplicative correction factor (actual / raw_estimate), EMA-smoothed
        self._cal_factors: Dict[str, float] = {}
        self._cal_counts: Dict[str, int] = {}

    def _raw_estimate(self, kind: str, params: Dict[str, Any], gpu_factor: float) -> Dict[str, Any]:
        k = (kind or "").strip().lower()
        w = int(params.get("width") or 576)
        h = int(params.get("height") or 1024)
        use_lightning = bool(params.get("use_lightning", True))

        if k in ("minimax_h3", "animate", "h3"):
            dur_val = params.get("duration_sec")
            dur_f = None
            if dur_val is not None and str(dur_val).strip() != "":
                try:
                    dur_f = float(dur_val)
                except (TypeError, ValueError):
                    dur_f = None
            length_val = params.get("length")
            snapped = _snap_h3_frames(dur_f, int(length_val) if length_val else None)
            actual_sec = round(snapped / 24.0, 2)
            steps = int(params.get("steps") or (8 if use_lightning else 20))

            # Context windows activate above 158 frames (~6.58s): window=124, overlap=39, stride=85
            if snapped <= 158:
                windows = 1
                eff_windows = 1.0
                eff_seq = snapped * 2.0  # output frames + driving ref frames
            else:
                windows = 1 + math.ceil((snapped - 124) / 85.0)
                eff_windows = max(2.0, (snapped - 39.0) / 85.0)
                eff_seq = 124.0 + snapped  # split_conds_to_windows=False

            px_ratio = max(0.25, (w * h) / (576.0 * 1024.0))
            tok_ratio = px_ratio * (eff_seq / 146.0)  # normalized to 3s 576x1024 (73f -> eff_seq=146)

            # Calibrated to real benchmarks:
            # G4/H100 (1.0): 3s 576p ~48s, 5s 576p ~95s, 6.5s ~145s, 10s ~380s, 12s ~570s
            # A100 40GB (2.0): 5s 576p ~195s, 10s 576p ~650s
            step_scale = steps / 8.0
            compute_mult = eff_windows * (0.65 * tok_ratio + 0.35 * (tok_ratio ** 2))
            diff_sec = 36.0 * compute_mult * step_scale * gpu_factor
            overhead_sec = (10.0 + 0.14 * snapped * px_ratio) * (0.6 + 0.4 * gpu_factor)
            total_sec = diff_sec + overhead_sec

            warning = ""
            if snapped > 158:
                warning = f"超过 6.5s 将启用 {windows} 窗滑窗推理，耗时呈非线性增长"
            elif px_ratio >= 1.5:
                warning = "高分辨率像素量大幅增加，耗时约为 576p 的 2.5 倍"

            return {
                "raw_sec": total_sec,
                "windows": windows,
                "snapped_frames": snapped,
                "actual_sec": actual_sec,
                "warning": warning,
            }

        if k in ("wan_i2v", "wan_flf2v", "i2v"):
            length = max(17, int(params.get("length") or 81))
            steps = int(params.get("steps") or (4 if use_lightning else 20))
            px_ratio = max(0.25, (w * h) / (832.0 * 480.0))
            len_ratio = (length / 81.0) ** 1.35
            cfg_mult = 1.0 if use_lightning else 1.85
            diff_sec = 22.0 * (0.6 * px_ratio + 0.4 * px_ratio * px_ratio) * len_ratio * (steps / 4.0) * cfg_mult * gpu_factor
            overhead_sec = 9.0 * (0.6 + 0.4 * gpu_factor)
            return {
                "raw_sec": diff_sec + overhead_sec,
                "windows": 1,
                "snapped_frames": length,
                "actual_sec": round(length / 16.0, 2),
                "warning": "关闭 4 步加速后耗时将增加约 8–9 倍" if not use_lightning else "",
            }

        if k in ("qwen_edit", "edit"):
            steps = int(params.get("steps") or (4 if use_lightning else 20))
            px_ratio = max(0.25, (w * h) / (896.0 * 1152.0))
            passes = 1
            if params.get("auto_face_lock"):
                passes += 1
            if params.get("preserve_makeup"):
                passes += 1
            cfg_mult = 1.0 if use_lightning else 1.8
            diff_sec = 9.0 * px_ratio * (steps / 4.0) * cfg_mult * passes * gpu_factor
            overhead_sec = (4.0 + 1.5 * passes) * (0.6 + 0.4 * gpu_factor)
            return {
                "raw_sec": diff_sec + overhead_sec,
                "windows": passes,
                "snapped_frames": 1,
                "actual_sec": 0.0,
                "warning": "",
            }

        if k in ("qwen_t2i", "t2i"):
            steps = int(params.get("steps") or (4 if use_lightning else 20))
            px_ratio = max(0.25, (w * h) / (896.0 * 1152.0))
            batch_size = max(1, int(params.get("batch_size") or 1))
            cfg_mult = 1.0 if use_lightning else 1.8
            diff_sec = 8.0 * px_ratio * (steps / 4.0) * cfg_mult * batch_size * gpu_factor
            overhead_sec = 4.0 * (0.6 + 0.4 * gpu_factor)
            return {
                "raw_sec": diff_sec + overhead_sec,
                "windows": 1,
                "snapped_frames": batch_size,
                "actual_sec": 0.0,
                "warning": "",
            }

        # SCAIL-2 / legacy Wan Animate fallback
        length = max(17, int(params.get("length") or 81))
        chunks = max(1, math.ceil(length / 76.0))
        px_ratio = max(0.25, (w * h) / (576.0 * 1024.0))
        steps = int(params.get("steps") or (10 if "scail" in k else (6 if use_lightning else 20)))
        diff_sec = 42.0 * chunks * px_ratio * (steps / 10.0) * gpu_factor
        overhead_sec = 12.0 * (0.6 + 0.4 * gpu_factor)
        return {
            "raw_sec": diff_sec + overhead_sec,
            "windows": chunks,
            "snapped_frames": length,
            "actual_sec": round(length / 16.0, 2),
            "warning": "",
        }

    def estimate(self, kind: str, params: Dict[str, Any], gpu_name: str = "") -> Dict[str, Any]:
        tier, gpu_factor = detect_gpu_tier(gpu_name)
        raw = self._raw_estimate(kind, params, gpu_factor)
        norm_kind = self._norm_kind(kind)

        with self._lock:
            cal = self._cal_factors.get(norm_kind, 1.0)
            cal_cnt = self._cal_counts.get(norm_kind, 0)

        est_sec = max(3.0, raw["raw_sec"] * cal)
        spread = 0.15 if cal_cnt >= 1 else 0.22
        return {
            "ok": True,
            "kind": norm_kind,
            "est_sec": int(round(est_sec)),
            "est_min_sec": max(2, int(round(est_sec * (1.0 - spread)))),
            "est_max_sec": max(4, int(round(est_sec * (1.0 + spread)))),
            "est_text": f"约 {format_duration_zh(est_sec)}",
            "windows": raw["windows"],
            "snapped_frames": raw["snapped_frames"],
            "actual_sec": raw["actual_sec"],
            "warning": raw["warning"],
            "gpu_tier": tier,
            "gpu_factor": gpu_factor,
            "calibrated": cal_cnt >= 1,
            "calibration_factor": round(cal, 3),
            "calibration_samples": cal_cnt,
        }

    def record_actual(self, kind: str, params: Dict[str, Any], actual_sec: float, gpu_name: str = "") -> None:
        """Update per-kind calibration multiplier using EMA after a real job completes."""
        if not actual_sec or actual_sec < 3.0:
            return
        _, gpu_factor = detect_gpu_tier(gpu_name)
        raw = self._raw_estimate(kind, params, gpu_factor)
        raw_sec = max(2.0, float(raw["raw_sec"]))
        ratio = actual_sec / raw_sec
        # Clamp outliers (e.g. cold model load or OOM retry) to [0.35, 3.0]
        ratio = max(0.35, min(3.0, ratio))
        norm_kind = self._norm_kind(kind)
        with self._lock:
            prev = self._cal_factors.get(norm_kind)
            cnt = self._cal_counts.get(norm_kind, 0)
            if prev is None:
                self._cal_factors[norm_kind] = ratio
            else:
                alpha = 0.45 if cnt < 3 else 0.3
                self._cal_factors[norm_kind] = prev * (1.0 - alpha) + ratio * alpha
            self._cal_counts[norm_kind] = cnt + 1

    def calibration_snapshot(self, gpu_name: str = "") -> Dict[str, Any]:
        tier, gpu_factor = detect_gpu_tier(gpu_name)
        with self._lock:
            factors = {k: round(v, 3) for k, v in self._cal_factors.items()}
            counts = dict(self._cal_counts)
        return {
            "gpu_name": gpu_name or "",
            "gpu_tier": tier,
            "gpu_factor": gpu_factor,
            "calibrated_kinds": factors,
            "sample_counts": counts,
        }

    @staticmethod
    def _norm_kind(kind: str) -> str:
        k = (kind or "").strip().lower()
        if k in ("animate", "h3", "minimax_h3"):
            return "minimax_h3"
        if k in ("i2v", "wan_i2v", "wan_flf2v"):
            return "wan_i2v"
        if k in ("edit", "qwen_edit"):
            return "qwen_edit"
        if k in ("t2i", "qwen_t2i"):
            return "qwen_t2i"
        return k or "minimax_h3"


estimator = EtaEstimator()
