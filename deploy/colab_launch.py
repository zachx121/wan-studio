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
REPO_DIR = Path(os.environ.get("WAN_STUDIO_DIR", "/content/wan-studio"))
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/content/ComfyUI"))
DRIVE_CACHE = Path(os.environ.get("WAN_DRIVE_CACHE", "/content/drive/MyDrive/wan_studio_cache"))
LARGE_MODEL_SUBDIRS = ("diffusion_models", "text_encoders", "vae", "checkpoints")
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


def setup_storage():
    if not drive_mounted():
        print("[Wan Studio] Google Drive not mounted; using ephemeral /content storage.", flush=True)
        return

    # Always persist outputs, inputs, and user LoRAs in Google Drive
    _link_dir(COMFYUI_DIR / "output", DRIVE_CACHE / "outputs")
    _link_dir(COMFYUI_DIR / "input", DRIVE_CACHE / "inputs")
    for msub in PERSIST_MODEL_SUBDIRS:
        _link_dir(COMFYUI_DIR / "models" / msub, DRIVE_CACHE / "models" / msub)

    if MODEL_STORAGE_MODE == "drive_symlink":
        for msub in LARGE_MODEL_SUBDIRS:
            _link_dir(COMFYUI_DIR / "models" / msub, DRIVE_CACHE / "models" / msub)
        print(f"[Wan Studio] Linked ALL models/outputs/inputs -> {DRIVE_CACHE} (drive_symlink mode)", flush=True)
    else:
        # Ensure large model dirs are real local NVMe directories (NOT FUSE symlinks!)
        for msub in LARGE_MODEL_SUBDIRS:
            d = COMFYUI_DIR / "models" / msub
            if d.is_symlink():
                d.unlink()
            d.mkdir(parents=True, exist_ok=True)
        if LOCAL_MODEL_SOURCE == "drive":
            _parallel_copy_drive_models_to_nvme()
        else:
            ensure_aria2()
            print(
                f"[Wan Studio] Local NVMe mode: outputs/inputs/loras -> Drive; large models -> local /content SSD via fast aria2c HF",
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


def start_tunnel(cloudflared_bin: str, port: int, log_path: str) -> str:
    subprocess.Popen(
        [cloudflared_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=open(log_path, "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for _ in range(40):
        time.sleep(0.5)
        try:
            txt = Path(log_path).read_text(errors="ignore")
            m = pattern.search(txt)
            if m:
                return m.group(0)
        except Exception:
            pass
    return f"http://127.0.0.1:{port}"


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

    # 3. Start ComfyUI (:8188) and wait until ready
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

    comfy_ready = False
    print("[Wan Studio] Waiting for ComfyUI (:8188) to initialize...", flush=True)
    for _ in range(90):
        time.sleep(1)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as r:
                if r.status == 200:
                    comfy_ready = True
                    break
        except Exception:
            pass
    if not comfy_ready:
        print("[Wan Studio] WARNING: ComfyUI did not respond within 90s. Tail of /content/comfyui.log:", flush=True)
        try:
            print(Path("/content/comfyui.log").read_text(errors="ignore")[-2000:], flush=True)
        except Exception:
            pass

    # 4. Open Cloudflare tunnels for both ComfyUI (:8188) and Wan Studio (:7860)
    cf = ensure_cloudflared()
    comfy_public_url = start_tunnel(cf, 8188, "/content/cf_comfy.log")
    studio_public_url = start_tunnel(cf, 7860, "/content/cf_studio.log")

    # 5. Start Wan Studio (:7860)
    env["COMFYUI_API_URL"] = "http://127.0.0.1:8188"
    env["COMFYUI_PUBLIC_URL"] = comfy_public_url
    env["STUDIO_OUTPUTS_DIR"] = str(COMFYUI_DIR / "output")
    env["STUDIO_INPUTS_DIR"] = str(COMFYUI_DIR / "input")
    env["STUDIO_PORT"] = "7860"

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

    # 6. Optionally start Unified Pro Studio Frontend (roop/run_studio.py :6006 -> proxies /api/wan/* to :7860)
    unified_public_url = ""
    unified_ready = False
    if UNIFIED_ROOP_UI:
        try:
            if not (ROOP_DIR / ".git").exists():
                print("[Wan Studio] Cloning unified Pro Studio frontend (zachx121/roop)...", flush=True)
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/zachx121/roop.git", str(ROOP_DIR)], check=True)
            else:
                subprocess.run(["git", "-C", str(ROOP_DIR), "pull", "--ff-only"], check=False)

            data_root = str(DRIVE_CACHE if drive_mounted() else COMFYUI_DIR)
            roop_env = env.copy()
            roop_env["WAN_BACKEND_URL"] = "http://127.0.0.1:7860"
            subprocess.Popen(
                [
                    sys.executable, "-u", str(ROOP_DIR / "run_studio.py"),
                    "--host", "127.0.0.1", "--port", "6006",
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
                unified_public_url = start_tunnel(cf, 6006, "/content/cf_unified.log")
        except Exception as e:
            print(f"[Wan Studio] Unified frontend skipped ({e}); fallback to standalone Wan Studio.", flush=True)

    print("=" * 64, flush=True)
    if unified_public_url:
        print(f"  Unified Pro Studio: {unified_public_url} ({'READY' if unified_ready else 'STARTING'})", flush=True)
    print(f"  Wan Studio URL:     {studio_public_url} ({'READY' if studio_ready else 'STARTING'})", flush=True)
    print(f"  ComfyUI Canvas URL: {comfy_public_url} ({'READY' if comfy_ready else 'STARTING'})", flush=True)
    print(f"  Storage Mode:       {MODEL_STORAGE_MODE} (source={LOCAL_MODEL_SOURCE})", flush=True)
    print(f"  Drive Cache:        {DRIVE_CACHE if drive_mounted() else 'disabled'}", flush=True)
    print(f"  Auto-stop timer:    {AUTO_STOP_HOURS}h", flush=True)
    print("=" * 64, flush=True)


if __name__ == "__main__":
    main()
