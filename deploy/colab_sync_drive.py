"""Download Wan Studio models & resource dependencies on a cheap CPU Colab VM and sync to Google Drive.

Usage (after mounting Google Drive at /content/drive):
    python3 deploy/colab_sync_drive.py --preset all
    python3 deploy/colab_sync_drive.py --preset wan
    python3 deploy/colab_sync_drive.py --preset qwen

Saves into /content/drive/MyDrive/wan_studio_cache:
  - models/{diffusion_models,text_encoders,vae,loras}/...
  - deps/ComfyUI.tar.gz          (ComfyUI + ComfyUI-Manager)
  - deps/cloudflared-linux-amd64 (Cloudflare tunnel binary)
  - deps/pip_wheels/             (Non-PyTorch ComfyUI Python wheel cache)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_CACHE = Path(os.environ.get("WAN_DRIVE_CACHE", str(DRIVE_ROOT / "wan_studio_cache")))
STAGE_DIR = Path("/content/wan_stage")

MODEL_PACKS = {
    "wan": [
        (
            "diffusion_models",
            "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            13.31,
        ),
        (
            "diffusion_models",
            "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            13.31,
        ),
        (
            "text_encoders",
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            6.27,
        ),
        (
            "vae",
            "wan_2.1_vae.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
            0.24,
        ),
        (
            "loras",
            "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            1.14,
        ),
        (
            "loras",
            "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            1.14,
        ),
    ],
    "qwen": [
        (
            "diffusion_models",
            "qwen_image_fp8_e4m3fn.safetensors",
            "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors",
            19.03,
        ),
        (
            "text_encoders",
            "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
            8.74,
        ),
        (
            "vae",
            "qwen_image_vae.safetensors",
            "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
            0.24,
        ),
        (
            "loras",
            "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
            "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
            0.79,
        ),
    ],
}


def run(cmd, check=True):
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "WanStudioSync/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def ensure_aria2():
    if shutil.which("aria2c"):
        return
    run(["apt-get", "-qq", "update"], check=False)
    run(["apt-get", "-qq", "install", "-y", "aria2"], check=False)


def sync_file(url: str, drive_dest: Path, expected_gb: float):
    drive_dest.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = remote_size(url)

    if drive_dest.is_file():
        actual = drive_dest.stat().st_size
        if expected_bytes > 0 and actual == expected_bytes:
            print(f"[skip] {drive_dest.name} ({actual / 1e9:.2f} GB, exact size verified)", flush=True)
            return
        if expected_bytes == 0 and actual > int(expected_gb * 0.9 * 1e9):
            print(f"[skip] {drive_dest.name} ({actual / 1e9:.2f} GB)", flush=True)
            return
        print(f"[re-download] {drive_dest.name} partial ({actual} vs {expected_bytes})", flush=True)

    # Download fast to local SSD first, then copy to Drive FUSE to avoid FUSE random-write stalls
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    local_file = STAGE_DIR / drive_dest.name
    t0 = time.time()
    print(f"[download] {drive_dest.name} (~{expected_gb:.2f} GB) -> local SSD...", flush=True)
    if shutil.which("aria2c"):
        run([
            "aria2c", "-x", "16", "-s", "16", "-k", "4M",
            "--continue=true", "--summary-interval=15", "--console-log-level=warn",
            "-d", str(STAGE_DIR), "-o", drive_dest.name, url,
        ])
    else:
        run(["curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(local_file), url])

    dl_sec = time.time() - t0
    size_gb = local_file.stat().st_size / (1024 ** 3)
    if expected_bytes > 0 and local_file.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"Size mismatch for {drive_dest.name}: got {local_file.stat().st_size}, expected {expected_bytes}"
        )
    print(f"[downloaded] {drive_dest.name}: {size_gb:.2f} GiB in {dl_sec:.1f}s ({size_gb * 1024 / max(dl_sec, 1):.1f} MiB/s)", flush=True)

    # Sync to Google Drive atomically via .tmp -> rename, then remove local staged copy to keep disk free
    tmp_drive = drive_dest.with_suffix(drive_dest.suffix + ".tmp")
    t1 = time.time()
    print(f"[sync->Drive] {drive_dest} ...", flush=True)
    shutil.copyfile(local_file, tmp_drive)
    os.replace(tmp_drive, drive_dest)
    local_file.unlink(missing_ok=True)
    sync_sec = time.time() - t1
    print(f"[synced] {drive_dest.name} -> Drive in {sync_sec:.1f}s ({size_gb * 1024 / max(sync_sec, 1):.1f} MiB/s)", flush=True)


def sync_deps():
    deps_dir = DRIVE_CACHE / "deps"
    deps_dir.mkdir(parents=True, exist_ok=True)

    # 1. cloudflared binary
    cf_dest = deps_dir / "cloudflared-linux-amd64"
    if not cf_dest.is_file() or cf_dest.stat().st_size < 10_000_000:
        print("[deps] Downloading cloudflared-linux-amd64...", flush=True)
        local_cf = STAGE_DIR / "cloudflared-linux-amd64"
        STAGE_DIR.mkdir(parents=True, exist_ok=True)
        run([
            "curl", "-fsSL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o", str(local_cf),
        ])
        shutil.copyfile(local_cf, cf_dest)
        local_cf.unlink(missing_ok=True)
    else:
        print(f"[skip] cloudflared-linux-amd64 ({cf_dest.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. ComfyUI + ComfyUI-Manager tarball + non-torch pip wheel cache
    tar_dest = deps_dir / "ComfyUI.tar.gz"
    comfy_tmp = STAGE_DIR / "ComfyUI"
    if not tar_dest.is_file() or tar_dest.stat().st_size < 5_000_000:
        if comfy_tmp.exists():
            shutil.rmtree(comfy_tmp)
        print("[deps] Cloning ComfyUI + ComfyUI-Manager...", flush=True)
        run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(comfy_tmp)])
        run([
            "git", "clone", "--depth", "1",
            "https://github.com/ltdrdata/ComfyUI-Manager.git",
            str(comfy_tmp / "custom_nodes" / "ComfyUI-Manager"),
        ])
        local_tar = STAGE_DIR / "ComfyUI.tar.gz"
        run(["tar", "-czf", str(local_tar), "-C", str(STAGE_DIR), "ComfyUI"])
        shutil.copyfile(local_tar, tar_dest)
        local_tar.unlink(missing_ok=True)
        print(f"[deps] Cached ComfyUI.tar.gz ({tar_dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"[skip] ComfyUI.tar.gz ({tar_dest.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 3. Non-PyTorch lightweight Python wheel cache (skip torch/torchvision/torchaudio/triton which Colab GPU pre-installs)
    wheels_dest = deps_dir / "pip_wheels"
    wheels_dest.mkdir(parents=True, exist_ok=True)
    if len(list(wheels_dest.glob("*.whl"))) < 5:
        if not (comfy_tmp / "requirements.txt").is_file() and tar_dest.is_file():
            STAGE_DIR.mkdir(parents=True, exist_ok=True)
            run(["tar", "-xzf", str(tar_dest), "-C", str(STAGE_DIR)])
        req_file = comfy_tmp / "requirements.txt"
        if req_file.is_file():
            skip_prefixes = ("torch", "torchvision", "torchaudio", "torchsde", "triton", "nvidia-")
            filtered = []
            for line in req_file.read_text().splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                low = s.lower().split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
                if low in skip_prefixes or low.startswith(("torch", "nvidia-")):
                    continue
                filtered.append(s)
            filtered.append("psutil")
            filtered_req = STAGE_DIR / "comfy_non_torch_reqs.txt"
            filtered_req.write_text("\n".join(filtered) + "\n")
            local_wheels = STAGE_DIR / "pip_wheels"
            local_wheels.mkdir(parents=True, exist_ok=True)
            print(f"[deps] Caching {len(filtered)} non-torch ComfyUI pip wheels...", flush=True)
            run([
                sys.executable, "-m", "pip", "download", "-q",
                "--no-deps", "-d", str(local_wheels), "-r", str(filtered_req),
            ], check=False)
            copied = 0
            for whl in local_wheels.iterdir():
                if whl.is_file() and not (wheels_dest / whl.name).exists():
                    shutil.copyfile(whl, wheels_dest / whl.name)
                    copied += 1
            shutil.rmtree(local_wheels, ignore_errors=True)
            print(f"[deps] Synced {copied} wheel files to Drive.", flush=True)
    else:
        print(f"[skip] pip_wheels ({len(list(wheels_dest.glob('*.whl')))} wheels cached)", flush=True)

    shutil.rmtree(comfy_tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["wan", "qwen", "all", "deps"], default="all")
    parser.add_argument("--skip-deps", action="store_true")
    args = parser.parse_args()

    if not DRIVE_ROOT.exists():
        raise SystemExit("ERROR: Google Drive is not mounted at /content/drive/MyDrive!")

    usage = shutil.disk_usage(DRIVE_ROOT)
    print(f"[Drive] Total={usage.total / 1e9:.1f} GB, Free={usage.free / 1e9:.1f} GB, Cache={DRIVE_CACHE}", flush=True)
    for sub in ("outputs", "inputs", "models/diffusion_models", "models/text_encoders", "models/vae", "models/loras", "models/checkpoints", "deps"):
        (DRIVE_CACHE / sub).mkdir(parents=True, exist_ok=True)

    ensure_aria2()

    if not args.skip_deps:
        sync_deps()

    packs = []
    if args.preset in ("wan", "all"):
        packs.extend(MODEL_PACKS["wan"])
    if args.preset in ("qwen", "all"):
        packs.extend(MODEL_PACKS["qwen"])

    for subdir, filename, url, expected_gb in packs:
        sync_file(url, DRIVE_CACHE / "models" / subdir / filename, expected_gb)

    print("\n=== Sync Complete! Drive cache summary ===", flush=True)
    run(["du", "-sh", str(DRIVE_CACHE / "deps"), str(DRIVE_CACHE / "models")], check=False)
    run(["find", str(DRIVE_CACHE / "models"), "-type", "f", "-exec", "ls", "-lh", "{}", "+"], check=False)


if __name__ == "__main__":
    main()
