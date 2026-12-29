"""Google Colab one-shot launcher for Wan Studio (:7860) + Native ComfyUI (:8188).

Performance & Persistence Design:
- Keeps outputs, inputs, and user LoRAs symlinked to Google Drive (/content/drive/MyDrive/wan_studio_cache)
  so generated assets and custom Civitai/HF LoRAs persist across sessions.
- Stores large multi-GB base weights (diffusion_models / text_encoders / vae) on LOCAL Colab NVMe SSD
  (/content/ComfyUI/models) to avoid 35 MB/s Google Drive FUSE read bottlenecks (10x faster model loading!).
  Populates local NVMe either via high-speed 16-connection aria2c from HuggingFace (~180 MB/s, default)
  or parallel multi-thread copy from Drive cache (LOCAL_MODEL_SOURCE=drive).
- Reuses Drive-cached ComfyUI snapshot, pip_wheels, and cloudflared binary.
- Exposes BOTH Wan Studio and Native ComfyUI Canvas via Cloudflare Quick Tunnels (zero signup).
"""
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

AUTO_STOP_HOURS = float(os.environ.get("AUTO_STOP_HOURS", "3"))
MODEL_PRESET = os.environ.get("MODEL_PRESET", "wan")  # wan | qwen | all | none
# Model storage mode on Colab:
#   "nvme_auto" (default): large models on local /content NVMe SSD; populates via fast parallel Drive copy
#                          if cached on Drive AND LOCAL_MODEL_SOURCE=drive, otherwise fast 16-conn aria2c HF!
#   "drive_symlink":       legacy symlink directly to Drive FUSE (0 local disk, slower ~35 MB/s cold load)
MODEL_STORAGE_MODE = os.environ.get("MODEL_STORAGE_MODE", "nvme_auto").lower()
LOCAL_MODEL_SOURCE = os.environ.get("LOCAL_MODEL_SOURCE", "hf").lower()  # hf | drive
UNIFIED_ROOP_UI = os.environ.get("UNIFIED_ROOP_UI", "1") != "0"
ROOP_DIR = Path(os.environ.get("ROOP_DIR", "/content/roop"))
ROOP_DRIVE_CACHE = Path(os.environ.get("ROOP_DRIVE_CACHE", "/content/drive/MyDrive/roop_cache"))
ROOP_THREADS = os.environ.get("ROOP_THREADS", "8")
REPO_DIR = Path(os.environ.get("WAN_STUDIO_DIR", "/content/wan-studio"))
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/content/ComfyUI"))
DRIVE_CACHE = Path(os.environ.get("WAN_DRIVE_CACHE", "/content/drive/MyDrive/wan_studio_cache"))
LARGE_MODEL_SUBDIRS = ("diffusion_models", "text_encoders", "vae", "checkpoints", "clip_vision")
PERSIST_MODEL_SUBDIRS = ("loras",)


def arm_auto_shutdown(hours: float):
    if hours <= 0:
        return

    def _timer():
        time.sleep(hours * 3600)
        print(f"[Wan Studio] Auto-shutdown triggered after {hours}h.", flush=True)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception:
            os._exit(0)

    threading.Thread(target=_timer, daemon=True).start()
    print(f"[Wan Studio] Auto-shutdown armed for {hours}h.", flush=True)


def drive_mounted() -> bool:
    return Path("/content/drive/MyDrive").exists()


def ensure_aria2():
    if shutil.which("aria2c"):
        return
    subprocess.run(["apt-get", "-qq", "update"], check=False)
    subprocess.run(["apt-get", "-qq", "install", "-y", "aria2"], check=False)


def restore_comfyui_snapshot():
    """Unpack cached ComfyUI + ComfyUI-Manager tarball from Drive if available."""
    if (COMFYUI_DIR / "main.py").exists():
        return
    tarball = DRIVE_CACHE / "deps" / "ComfyUI.tar.gz"
    if drive_mounted() and tarball.is_file():
        print(f"[Wan Studio] Restoring ComfyUI snapshot from {tarball}...", flush=True)
        COMFYUI_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(tarball), "-C", str(COMFYUI_DIR.parent)], check=True)


def _link_dir(dst: Path, src: Path):
    src.mkdir(parents=True, exist_ok=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        for item in dst.iterdir():
            target = src / item.name
            if not target.exists():
                shutil.move(str(item), str(target))
        shutil.rmtree(dst, ignore_errors=True)
    dst.symlink_to(src)


def _parallel_copy_drive_models_to_nvme():
    """Copy Drive-cached large models to local /content NVMe SSD using parallel streams."""
    if not drive_mounted():
        return
    tasks = []
    for msub in LARGE_MODEL_SUBDIRS:
        src_dir = DRIVE_CACHE / "models" / msub
        dst_dir = COMFYUI_DIR / "models" / msub
        # If dst_dir was previously a symlink, replace with real local directory
        if dst_dir.is_symlink():
            dst_dir.unlink()
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.is_dir():
            continue
        for f in sorted(src_dir.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            if MODEL_PRESET == "wan" and "qwen" in f.name.lower():
                continue
            if MODEL_PRESET == "qwen" and ("wan" in f.name.lower() or "umt5" in f.name.lower()):
                continue
            dst = dst_dir / f.name
            if dst.is_file() and dst.stat().st_size == f.stat().st_size:
                print(f"  [nvme-hit] {msub}/{f.name}", flush=True)
                continue
            tasks.append((f, dst, msub))

    if not tasks:
        return

    total_gb = sum(f.stat().st_size for f, _, _ in tasks) / (1024 ** 3)
    print(
        f"[Wan Studio] Parallel-copying {len(tasks)} cached models ({total_gb:.1f} GiB) from Drive -> local NVMe SSD...",
        flush=True,
    )
    t0 = time.time()

    def _copy_one(item):
        src, dst, msub = item
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        st = time.time()
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        gb = dst.stat().st_size / (1024 ** 3)
        dt = max(0.1, time.time() - st)
        print(f"  [nvme-ready] {msub}/{src.name} ({gb:.2f} GiB in {dt:.1f}s, {gb * 1024 / dt:.0f} MiB/s)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_copy_one, tasks))
    print(f"[Wan Studio] Local NVMe model staging done in {time.time() - t0:.1f}s!", flush=True)


def _stage_drive_loras_to_nvme():
    """Parallel-copy user-persisted Drive LoRAs (Civitai/HF) into local NVMe so ComfyUI never reads multi-GB LoRAs over 35 MB/s FUSE."""
    src_dir = DRIVE_CACHE / "models" / "loras"
    dst_dir = COMFYUI_DIR / "models" / "loras"
    if dst_dir.is_symlink():
        dst_dir.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src_dir.is_dir():
        return
    tasks = []
    for f in sorted(src_dir.iterdir()):
        if not f.is_file() or f.name.startswith("."):
            continue
        dst = dst_dir / f.name
        if dst.is_file() and dst.stat().st_size == f.stat().st_size:
            continue
        tasks.append((f, dst))
    if not tasks:
        return
    total_mb = sum(f.stat().st_size for f, _ in tasks) / (1024 ** 2)
    print(f"[Wan Studio] Staging {len(tasks)} persisted LoRAs ({total_mb:.0f} MiB) from Drive -> local NVMe SSD...", flush=True)
    def _copy_lora(item):
        src, dst = item
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_copy_lora, tasks))


def setup_storage():
    if not drive_mounted():
        print("[Wan Studio] Google Drive not mounted; using ephemeral /content storage.", flush=True)
        return

    # Persist outputs & inputs in Google Drive; keep ALL model weights (including multi-GB Turbo/Lightning LoRAs)
    # on fast local Colab NVMe SSD so ComfyUI loads models & switches LoRAs at ~3 GB/s instead of 35 MB/s FUSE!
    # In Unified Pro Studio mode, share BOTH outputs/wan AND inputs with roop_cache so 资产库 sees all media seamlessly.
    wan_outputs_dir = (ROOP_DRIVE_CACHE / "outputs" / "wan") if UNIFIED_ROOP_UI else (DRIVE_CACHE / "outputs")
    wan_inputs_dir = (ROOP_DRIVE_CACHE / "inputs") if UNIFIED_ROOP_UI else (DRIVE_CACHE / "inputs")
    _link_dir(COMFYUI_DIR / "output", wan_outputs_dir)
    _link_dir(COMFYUI_DIR / "input", wan_inputs_dir)

    if MODEL_STORAGE_MODE == "drive_symlink":
        for msub in PERSIST_MODEL_SUBDIRS + LARGE_MODEL_SUBDIRS:
            _link_dir(COMFYUI_DIR / "models" / msub, DRIVE_CACHE / "models" / msub)
        print(f"[Wan Studio] Linked ALL models/outputs/inputs -> {DRIVE_CACHE} (drive_symlink mode)", flush=True)
    else:
        # Ensure ALL model dirs (including loras/) are real local NVMe directories (NOT FUSE symlinks!)
        for msub in LARGE_MODEL_SUBDIRS:
            d = COMFYUI_DIR / "models" / msub
            if d.is_symlink():
                d.unlink()
            d.mkdir(parents=True, exist_ok=True)
        _stage_drive_loras_to_nvme()
        if LOCAL_MODEL_SOURCE == "drive":
            _parallel_copy_drive_models_to_nvme()
        else:
            ensure_aria2()
            print(
                f"[Wan Studio] Local NVMe mode: outputs/inputs -> Drive; models + LoRAs -> local /content NVMe SSD (zero FUSE read stall!)",
                flush=True,
            )


def ensure_cloudflared() -> str:
    bin_path = Path("/usr/local/bin/cloudflared")
    if bin_path.exists():
        return str(bin_path)

    cached_bin = DRIVE_CACHE / "deps" / "cloudflared-linux-amd64"
    if drive_mounted() and cached_bin.is_file():
        print(f"[Wan Studio] Restoring cloudflared from {cached_bin}...", flush=True)
        shutil.copy2(cached_bin, bin_path)
        bin_path.chmod(0o755)
        return str(bin_path)

    print("[Wan Studio] Installing cloudflared...", flush=True)
    subprocess.run(
        [
            "curl", "-fsSL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o", str(bin_path),
        ],
        check=True,
    )
    bin_path.chmod(0o755)
    return str(bin_path)


def setup_roop_environment():
    """Clone/update zachx121/roop, link roop_cache on Drive, install GPU swapper deps & models."""
    import site
    import tarfile

    if not (ROOP_DIR / ".git").exists():
        print("[Wan Studio] Cloning unified Pro Studio frontend (zachx121/roop)...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/zachx121/roop.git", str(ROOP_DIR)], check=True)
    else:
        subprocess.run(["git", "-C", str(ROOP_DIR), "pull", "--ff-only"], check=False)

    # Link Roop persistent directories (models, heads, inputs, outputs, insightface, gfpgan)
    if drive_mounted():
        for sub in ("models", "insightface", "heads", "inputs", "outputs", "gfpgan_weights"):
            (ROOP_DRIVE_CACHE / sub).mkdir(parents=True, exist_ok=True)
        _link_dir(ROOP_DIR / "models", ROOP_DRIVE_CACHE / "models")
        _link_dir(ROOP_DIR / "heads", ROOP_DRIVE_CACHE / "heads")
        _link_dir(ROOP_DIR / "inputs", ROOP_DRIVE_CACHE / "inputs")
        _link_dir(ROOP_DIR / "outputs", ROOP_DRIVE_CACHE / "outputs")
        _link_dir(Path("/root/.insightface"), ROOP_DRIVE_CACHE / "insightface")
        _link_dir(ROOP_DIR / "gfpgan" / "weights", ROOP_DRIVE_CACHE / "gfpgan_weights")

    # Install Roop GPU inference deps if missing (onnxruntime-gpu, insightface, gfpgan + pure-python basicsr)
    need_deps = False
    for mod in ("onnxruntime", "insightface", "gfpgan"):
        try:
            __import__(mod)
        except Exception:
            need_deps = True
            break
    if need_deps:
        print("[Wan Studio] Installing Roop GPU face-swapper dependencies (onnxruntime-gpu, insightface, gfpgan)...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime-gpu", "insightface==0.7.3", "facexlib", "addict", "lmdb", "yapf"],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "gfpgan==1.3.8"],
            check=True,
        )

    site_dir = Path(site.getsitepackages()[0])
    basicsr_dst = site_dir / "basicsr"
    if not basicsr_dst.exists():
        print("[Wan Studio] Installing pure-Python basicsr 1.4.2 (torchvision compat patch)...", flush=True)
        tmp_dir = Path("/tmp/basicsr_extract")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tar_path = tmp_dir / "basicsr-1.4.2.tar.gz"
        urllib.request.urlretrieve("https://github.com/XPixelGroup/BasicSR/archive/refs/tags/v1.4.2.tar.gz", tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp_dir)
        shutil.copytree(next(tmp_dir.glob("BasicSR-*/basicsr")), basicsr_dst)
        (basicsr_dst / "version.py").write_text("__version__ = '1.4.2'\n__gitsha__ = 'unknown'\nversion_info = (1, 4, 2)\n", encoding="utf-8")
        deg_file = basicsr_dst / "data" / "degradations.py"
        if deg_file.exists():
            txt = deg_file.read_text(encoding="utf-8")
            deg_file.write_text(
                txt.replace(
                    "from torchvision.transforms.functional_tensor import rgb_to_grayscale",
                    "from torchvision.transforms.functional import rgb_to_grayscale",
                ),
                encoding="utf-8",
            )

    # Ensure core Roop swapper & enhancer weights exist in models/ (instant skip if cached in Drive)
    models_dir = ROOP_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    roop_weights = [
        (
            "inswapper_128.onnx",
            [
                "https://huggingface.co/CountFloyd/deepfake/resolve/main/inswapper_128.onnx",
                "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
            ],
        ),
        (
            "GFPGANv1.4.pth",
            ["https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"],
        ),
    ]
    for fname, urls in roop_weights:
        dst = models_dir / fname
        if dst.is_file() and dst.stat().st_size > 10 * 1024 * 1024:
            continue
        for url in urls:
            try:
                print(f"[Wan Studio] Downloading Roop weight {fname}...", flush=True)
                subprocess.run(["curl", "-fsSL", "-o", str(dst), url], check=True)
                if dst.is_file() and dst.stat().st_size > 10 * 1024 * 1024:
                    break
            except Exception as e:
                print(f"[Wan Studio] Retry {fname} ({e})", flush=True)


def start_tunnel(
    cloudflared_bin: str,
    port: int,
    log_path: str,
    retries: int = 3,
    timeout_sec: float = 25.0,
) -> str:
    """Start a Cloudflare Quick Tunnel with retry + backoff against 429 burst limits.
    Defaults to --protocol http2 (TCP/TLS) to avoid QUIC/UDP packet-loss throttling on proxies/ISPs.
    """
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    cf_proto = os.environ.get("CLOUDFLARED_PROTOCOL", "http2").strip().lower()
    cmd = [cloudflared_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"]
    if cf_proto in ("http2", "quic", "auto"):
        cmd.extend(["--protocol", cf_proto])

    for attempt in range(1, max(1, retries) + 1):
        log_file = open(log_path, "w")
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            time.sleep(0.5)
            try:
                txt = Path(log_path).read_text(errors="ignore")
                m = pattern.search(txt)
                if m:
                    return m.group(0)
            except Exception:
                pass
            if proc.poll() is not None:
                break

        # Failed / timed out on this attempt: log reason, kill stale proc, backoff & retry
        err_tail = ""
        try:
            lines = [ln.strip() for ln in Path(log_path).read_text(errors="ignore").splitlines() if ln.strip()]
            err_tail = " | ".join(lines[-2:])[:220]
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            log_file.close()
        except Exception:
            pass
        if attempt < retries:
            backoff = min(12, 3 * attempt)
            print(
                f"[Wan Studio] Quick Tunnel :{port} attempt {attempt}/{retries} failed ({err_tail or 'timeout'}); retrying in {backoff}s...",
                flush=True,
            )
            time.sleep(backoff)
        else:
            print(
                f"[Wan Studio] WARNING: Quick Tunnel :{port} failed after {retries} attempts ({err_tail or 'timeout'}).",
                flush=True,
            )
    return f"http://127.0.0.1:{port}"


def _is_http_alive(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _stop_stale_processes(patterns):
    """Terminate stale background processes from a previous Cell 5 run so hot-restarts actually load fresh code."""
    for pat in patterns:
        subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    for pat in patterns:
        subprocess.run(["pkill", "-9", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.3)


def main():
    arm_auto_shutdown(AUTO_STOP_HOURS)

    # 1. Restore cached ComfyUI snapshot & configure hybrid NVMe + Drive storage BEFORE install
    restore_comfyui_snapshot()
    setup_storage()

    # 2. Install/verify ComfyUI dependencies & download any missing models (into local NVMe SSD!)
    env = os.environ.copy()
    env["COMFYUI_DIR"] = str(COMFYUI_DIR)
    env["COMFYUI_MODELS_DIR"] = str(COMFYUI_DIR / "models")
    wheel_cache = DRIVE_CACHE / "deps" / "pip_wheels"
    if drive_mounted() and wheel_cache.is_dir():
        env["PIP_WHEEL_CACHE"] = str(wheel_cache)

    subprocess.run(["bash", str(REPO_DIR / "deploy" / "install_comfyui.sh"), MODEL_PRESET], env=env, check=True)

    # 3. Start ComfyUI (:8188) only if not already healthy (keeps 39GB H3 models warm in VRAM on Cell 5 hot-restart!)
    comfy_ready = _is_http_alive("http://127.0.0.1:8188/system_stats", timeout=2.0)
    if comfy_ready:
        print("[Wan Studio] ComfyUI (:8188) already running & healthy (preserving GPU VRAM models).", flush=True)
    else:
        comfy_args = [
            sys.executable, str(COMFYUI_DIR / "main.py"),
            "--listen", "127.0.0.1", "--port", "8188", "--enable-cors-header", "*",
        ]
        if os.environ.get("COMFYUI_EXTRA_ARGS"):
            comfy_args.extend(os.environ["COMFYUI_EXTRA_ARGS"].split())
        subprocess.Popen(
            comfy_args,
            stdout=open("/content/comfyui.log", "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        print("[Wan Studio] Waiting for ComfyUI (:8188) to initialize...", flush=True)
        for _ in range(90):
            time.sleep(1)
            if _is_http_alive("http://127.0.0.1:8188/system_stats", timeout=2.0):
                comfy_ready = True
                break
        if not comfy_ready:
            print("[Wan Studio] WARNING: ComfyUI did not respond within 90s. Tail of /content/comfyui.log:", flush=True)
            try:
                print(Path("/content/comfyui.log").read_text(errors="ignore")[-2000:], flush=True)
            except Exception:
                pass

    # 4. Restart stale web/proxy servers & tunnels so Cell 5 re-run 100% loads the latest Python & UI code
    print("[Wan Studio] Refreshing Wan Studio (:7860) & Unified Pro Studio (:6006) servers...", flush=True)
    _stop_stale_processes([
        "studio.server",
        "run_studio.py",
        "cloudflared tunnel",
    ])

    # Tunnel strategy:
    # - Emit UNIFIED_LOCAL_READY=http://127.0.0.1:6006 immediately once :6006 is healthy so Colab Cell 5
    #   can expose the official Google Colab high-speed proxyPort(6006) URL without waiting for cloudflared.
    # - When ENABLE_CLOUDFLARED=1 (default): allocate the #1 Quick Tunnel (--protocol http2) to :6006 as backup.
    enable_cf = os.environ.get("ENABLE_CLOUDFLARED", "1") != "0"
    cf = ensure_cloudflared() if enable_cf else ""
    expose_comfy = enable_cf and os.environ.get("EXPOSE_COMFY_TUNNEL", "0" if UNIFIED_ROOP_UI else "1") == "1"
    comfy_public_url = "http://127.0.0.1:8188"
    studio_public_url = "http://127.0.0.1:7860"

    # 5. Start Wan Studio (:7860)
    env["COMFYUI_API_URL"] = "http://127.0.0.1:8188"
    env["COMFYUI_PUBLIC_URL"] = comfy_public_url
    env["STUDIO_OUTPUTS_DIR"] = str(COMFYUI_DIR / "output")
    env["STUDIO_INPUTS_DIR"] = str(COMFYUI_DIR / "input")
    env["STUDIO_PORT"] = "7860"
    if drive_mounted() and MODEL_STORAGE_MODE != "drive_symlink":
        env["WAN_DRIVE_LORAS_DIR"] = str(DRIVE_CACHE / "models" / "loras")

    subprocess.Popen(
        [sys.executable, "-u", "-m", "studio.server"],
        cwd=str(REPO_DIR),
        env=env,
        stdout=open("/content/wan_studio.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    studio_ready = False
    for _ in range(15):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen("http://127.0.0.1:7860/api/wan/health", timeout=2) as r:
                if r.status == 200:
                    studio_ready = True
                    break
        except Exception:
            pass

    # 6. Start Unified Pro Studio Frontend (roop/run_studio.py :6006 -> proxies /api/wan/* to :7860)
    #    and allocate the #1 Cloudflare Quick Tunnel exclusively to :6006 FIRST!
    unified_public_url = ""
    unified_ready = False
    if UNIFIED_ROOP_UI:
        try:
            setup_roop_environment()
            data_root = str(ROOP_DRIVE_CACHE if drive_mounted() else ROOP_DIR)
            roop_env = env.copy()
            roop_env["WAN_BACKEND_URL"] = "http://127.0.0.1:7860"
            subprocess.Popen(
                [
                    sys.executable, "-u", str(ROOP_DIR / "run_studio.py"),
                    "--host", "127.0.0.1", "--port", "6006",
                    "--provider", "cuda",
                    "--threads", str(ROOP_THREADS),
                    "--data-dir", data_root,
                    "--wan-url", "http://127.0.0.1:7860",
                ],
                cwd=str(ROOP_DIR),
                env=roop_env,
                stdout=open("/content/unified_studio.log", "w"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            for _ in range(20):
                time.sleep(0.5)
                try:
                    with urllib.request.urlopen("http://127.0.0.1:6006/api/wan/health", timeout=2) as r:
                        if r.status == 200:
                            unified_ready = True
                            break
                except Exception:
                    pass
            if unified_ready:
                print("[Wan Studio] UNIFIED_LOCAL_READY=http://127.0.0.1:6006", flush=True)
                if enable_cf:
                    unified_public_url = start_tunnel(cf, 6006, "/content/cf_unified.log", retries=4)
                else:
                    unified_public_url = "http://127.0.0.1:6006"
        except Exception as e:
            print(f"[Wan Studio] Unified frontend skipped ({e}); fallback to standalone Wan Studio.", flush=True)

    # Open optional secondary tunnels only if cloudflared is enabled and explicitly needed
    need_standalone_tunnel = enable_cf and (
        not UNIFIED_ROOP_UI
        or not unified_public_url.startswith("https://")
        or os.environ.get("EXPOSE_STANDALONE_WAN_TUNNEL", "0") == "1"
    )
    if need_standalone_tunnel:
        if unified_public_url.startswith("https://"):
            time.sleep(1.5)
        studio_public_url = start_tunnel(cf, 7860, "/content/cf_studio.log", retries=3)

    if expose_comfy:
        time.sleep(1.5)
        comfy_public_url = start_tunnel(cf, 8188, "/content/cf_comfy.log", retries=3)

    print("=" * 64, flush=True)
    if unified_public_url:
        print(f"  Unified Pro Studio: {unified_public_url} ({'READY' if unified_ready else 'STARTING'})", flush=True)
    if studio_public_url.startswith("https://"):
        print(f"  Wan Studio URL:     {studio_public_url} ({'READY' if studio_ready else 'STARTING'})", flush=True)
    else:
        print(f"  Wan Studio Backend: {studio_public_url} ({'READY' if studio_ready else 'STARTING'}, via Unified Studio)", flush=True)
    if comfy_public_url.startswith("https://"):
        print(f"  ComfyUI Canvas URL: {comfy_public_url} ({'READY' if comfy_ready else 'STARTING'})", flush=True)
    else:
        print(f"  ComfyUI Backend:    {comfy_public_url} ({'READY' if comfy_ready else 'STARTING'}, local-only; set EXPOSE_COMFY_TUNNEL=1 to expose)", flush=True)
    print(f"  Storage Mode:       {MODEL_STORAGE_MODE} (source={LOCAL_MODEL_SOURCE})", flush=True)
    print(f"  Drive Cache:        {DRIVE_CACHE if drive_mounted() else 'disabled'}", flush=True)
    print(f"  Auto-stop timer:    {AUTO_STOP_HOURS}h", flush=True)
    print("=" * 64, flush=True)

    # Keep Cell 5 actively executing so Colab Pro+ automatic Background Execution stays alive
    # even when the user closes the browser tab or puts their laptop to sleep!
    if os.environ.get("KEEP_CELL_ALIVE", "1") != "0":
        print("[Wan Studio] Keep-alive active (Colab Pro+ background execution protected; safe to close tab/sleep).", flush=True)
        try:
            while True:
                time.sleep(300)
                print(f"[Wan Studio] Heartbeat OK ({time.strftime('%H:%M:%S')})", flush=True)
        except KeyboardInterrupt:
            print("[Wan Studio] Keep-alive stopped by user.", flush=True)


if __name__ == "__main__":
    main()
