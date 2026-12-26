"""Google Colab one-shot launcher for Wan Studio (:7860) + Native ComfyUI (:8188).

Features:
- Reuses pre-synced models, ComfyUI snapshot, pip wheels, and cloudflared from Google Drive
  (/content/drive/MyDrive/wan_studio_cache) to avoid wasting GPU compute units on downloads
- Persists outputs, inputs, and all model/LoRA folders in Google Drive
- Auto-arms a safety auto-shutdown timer (default 3 hours) via google.colab.runtime.unassign()
- Exposes BOTH Wan Studio and Native ComfyUI Canvas via Cloudflare Quick Tunnels (zero signup)
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

AUTO_STOP_HOURS = float(os.environ.get("AUTO_STOP_HOURS", "3"))
MODEL_PRESET = os.environ.get("MODEL_PRESET", "wan")  # wan | qwen | all | none
REPO_DIR = Path(os.environ.get("WAN_STUDIO_DIR", "/content/wan-studio"))
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/content/ComfyUI"))
DRIVE_CACHE = Path(os.environ.get("WAN_DRIVE_CACHE", "/content/drive/MyDrive/wan_studio_cache"))
MODEL_SUBDIRS = ("diffusion_models", "text_encoders", "vae", "loras", "checkpoints")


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


def restore_comfyui_snapshot():
    """Unpack cached ComfyUI + ComfyUI-Manager tarball from Drive if available."""
    if (COMFYUI_DIR / "main.py").exists():
        return
    tarball = DRIVE_CACHE / "deps" / "ComfyUI.tar.gz"
    if drive_mounted() and tarball.is_file():
        print(f"[Wan Studio] Restoring ComfyUI snapshot from {tarball}...", flush=True)
        COMFYUI_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(tarball), "-C", str(COMFYUI_DIR.parent)], check=True)


def setup_drive_links():
    if not drive_mounted():
        print("[Wan Studio] Google Drive not mounted; using ephemeral /content storage.", flush=True)
        return

    for sub in ("outputs", "inputs"):
        (DRIVE_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for msub in MODEL_SUBDIRS:
        (DRIVE_CACHE / "models" / msub).mkdir(parents=True, exist_ok=True)

    # Link outputs, inputs, and all model folders to Drive BEFORE install_comfyui.sh runs
    # so pre-downloaded weights are immediately recognized and skipped.
    link_map = [
        (COMFYUI_DIR / "output", DRIVE_CACHE / "outputs"),
        (COMFYUI_DIR / "input", DRIVE_CACHE / "inputs"),
    ]
    for msub in MODEL_SUBDIRS:
        link_map.append((COMFYUI_DIR / "models" / msub, DRIVE_CACHE / "models" / msub))

    for dst, src in link_map:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.exists():
            # Move any non-conflicting files into Drive before replacing with symlink
            for item in dst.iterdir():
                target = src / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))
            shutil.rmtree(dst, ignore_errors=True)
        dst.symlink_to(src)

    print(f"[Wan Studio] Linked models/outputs/inputs -> {DRIVE_CACHE}", flush=True)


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

    # 1. Restore cached ComfyUI snapshot & link Drive models/outputs/inputs BEFORE install
    restore_comfyui_snapshot()
    setup_drive_links()

    # 2. Install/verify ComfyUI dependencies & any missing models
    env = os.environ.copy()
    env["COMFYUI_DIR"] = str(COMFYUI_DIR)
    env["COMFYUI_MODELS_DIR"] = str(COMFYUI_DIR / "models")
    wheel_cache = DRIVE_CACHE / "deps" / "pip_wheels"
    if drive_mounted() and wheel_cache.is_dir():
        env["PIP_WHEEL_CACHE"] = str(wheel_cache)

    subprocess.run(["bash", str(REPO_DIR / "deploy" / "install_comfyui.sh"), MODEL_PRESET], env=env, check=True)

    # Ensure Drive links remain intact after install
    setup_drive_links()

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

    import urllib.request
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
            with urllib.request.urlopen("http://127.0.0.1:7860/api/status", timeout=2) as r:
                if r.status == 200:
                    studio_ready = True
                    break
        except Exception:
            pass

    print("=" * 64, flush=True)
    print(f"  Wan Studio URL:     {studio_public_url} ({'READY' if studio_ready else 'STARTING'})", flush=True)
    print(f"  ComfyUI Canvas URL: {comfy_public_url} ({'READY' if comfy_ready else 'STARTING'})", flush=True)
    print(f"  Drive Cache:        {DRIVE_CACHE if drive_mounted() else 'disabled'}", flush=True)
    print(f"  Auto-stop timer:    {AUTO_STOP_HOURS}h", flush=True)
    print("=" * 64, flush=True)


if __name__ == "__main__":
    main()
