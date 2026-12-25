"""Google Colab one-shot launcher for Wan Studio (:7860) + Native ComfyUI (:8188).

Features:
- Persists outputs, inputs, and LoRAs in Google Drive (/content/drive/MyDrive/wan_studio_cache)
- Auto-arms a safety auto-shutdown timer (default 3 hours) via google.colab.runtime.unassign()
- Exposes BOTH Wan Studio and Native ComfyUI Canvas via Cloudflare Quick Tunnels (zero signup)
"""
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

AUTO_STOP_HOURS = float(os.environ.get("AUTO_STOP_HOURS", "3"))
MODEL_PRESET = os.environ.get("MODEL_PRESET", "wan")  # wan | qwen | all | none
REPO_DIR = Path(os.environ.get("WAN_STUDIO_DIR", "/content/wan-studio"))
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/content/ComfyUI"))
DRIVE_CACHE = Path("/content/drive/MyDrive/wan_studio_cache")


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


def setup_drive_links():
    if not Path("/content/drive/MyDrive").exists():
        print("[Wan Studio] Google Drive not mounted; using ephemeral /content storage.", flush=True)
        return
    for sub in ("outputs", "inputs", "loras"):
        (DRIVE_CACHE / sub).mkdir(parents=True, exist_ok=True)

    # Link outputs, inputs, and user loras to Drive so assets & LoRAs persist across sessions
    link_map = [
        (COMFYUI_DIR / "output", DRIVE_CACHE / "outputs"),
        (COMFYUI_DIR / "input", DRIVE_CACHE / "inputs"),
        (COMFYUI_DIR / "models" / "loras", DRIVE_CACHE / "loras"),
    ]
    for dst, src in link_map:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            subprocess.run(["rm", "-rf", str(dst)], check=False)
        dst.symlink_to(src)
    print(f"[Wan Studio] Linked outputs/inputs/loras -> {DRIVE_CACHE}", flush=True)


def ensure_cloudflared() -> str:
    bin_path = Path("/usr/local/bin/cloudflared")
    if not bin_path.exists():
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
    proc = subprocess.Popen(
        [cloudflared_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=open(log_path, "w"),
        stderr=subprocess.STDOUT,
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

    # 1. Install ComfyUI & models
    env = os.environ.copy()
    env["COMFYUI_DIR"] = str(COMFYUI_DIR)
    env["COMFYUI_MODELS_DIR"] = str(COMFYUI_DIR / "models")
    subprocess.run(["bash", str(REPO_DIR / "deploy" / "install_comfyui.sh"), MODEL_PRESET], env=env, check=True)

    # 2. Link Drive cache for outputs/inputs/loras
    setup_drive_links()

    # 3. Start ComfyUI (:8188)
    subprocess.Popen(
        [sys.executable, str(COMFYUI_DIR / "main.py"), "--listen", "127.0.0.1", "--port", "8188", "--enable-cors-header", "*"],
        stdout=open("/content/comfyui.log", "w"),
        stderr=subprocess.STDOUT,
    )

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
    )

    time.sleep(2)
    print("=" * 64, flush=True)
    print(f"  Wan Studio URL:     {studio_public_url}", flush=True)
    print(f"  ComfyUI Canvas URL: {comfy_public_url}", flush=True)
    print(f"  Auto-stop timer:    {AUTO_STOP_HOURS}h", flush=True)
    print("=" * 64, flush=True)


if __name__ == "__main__":
    main()
