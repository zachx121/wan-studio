"""Asset library management with path-traversal protection."""
import mimetypes
import shutil
from pathlib import Path
from typing import Dict, List

from .config import INPUTS_DIR, OUTPUTS_DIR

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".gif"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

ROOT_MAP = {
    "outputs": OUTPUTS_DIR,
    "inputs": INPUTS_DIR,
}


def is_within_dir(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def get_root(category: str) -> Path:
    root = ROOT_MAP.get(category)
    if root is None:
        raise ValueError(f"Invalid category: {category}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def list_assets(category: str = "outputs", folder: str = "") -> Dict:
    root = get_root(category)
    # Collect all folders under root
    folders = [""]
    for p in sorted(root.rglob("*")):
        if p.is_dir() and not p.name.startswith("."):
            folders.append(p.relative_to(root).as_posix())

    target_dir = (root / folder).resolve() if folder else root.resolve()
    if not is_within_dir(target_dir, root) or not target_dir.exists():
        target_dir = root.resolve()
        folder = ""

    items: List[Dict] = []
    # List files in selected folder (recursive if folder == "" so everything is easy to find)
    iterator = target_dir.rglob("*") if folder == "" else target_dir.iterdir()
    for p in iterator:
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext not in MEDIA_EXTS:
            continue
        rel = p.relative_to(root).as_posix()
        st = p.stat()
        media_type = "video" if ext in VIDEO_EXTS else "image"
        items.append(
            {
                "name": p.name,
                "rel_path": rel,
                "folder": p.parent.relative_to(root).as_posix() if p.parent != root else "",
                "category": category,
                "type": media_type,
                "size_bytes": st.st_size,
                "mtime": int(st.st_mtime),
                "url": f"/api/media/{category}/{rel}",
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {
        "category": category,
        "folder": folder,
        "folders": folders,
        "items": items,
    }


def create_folder(category: str, folder_name: str) -> str:
    root = get_root(category)
    clean = folder_name.strip().strip("/\\")
    if not clean or ".." in clean:
        raise ValueError("Invalid folder name")
    target = (root / clean).resolve()
    if not is_within_dir(target, root):
        raise ValueError("Folder outside root")
    target.mkdir(parents=True, exist_ok=True)
    return target.relative_to(root).as_posix()


def delete_asset(category: str, rel_path: str) -> bool:
    root = get_root(category)
    target = (root / rel_path).resolve()
    if not is_within_dir(target, root) or not target.is_file():
        raise ValueError("Invalid asset path")
    target.unlink()
    return True


def move_asset(category: str, rel_path: str, target_folder: str) -> str:
    root = get_root(category)
    src = (root / rel_path).resolve()
    if not is_within_dir(src, root) or not src.is_file():
        raise ValueError("Invalid source path")
    dest_dir = (root / target_folder).resolve() if target_folder else root.resolve()
    if not is_within_dir(dest_dir, root):
        raise ValueError("Invalid destination folder")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists() and dest != src:
        stem, suf = src.stem, src.suffix
        i = 1
        while (dest_dir / f"{stem}_{i}{suf}").exists():
            i += 1
        dest = dest_dir / f"{stem}_{i}{suf}"
    shutil.move(str(src), str(dest))
    return dest.relative_to(root).as_posix()


def rename_asset(category: str, rel_path: str, new_name: str) -> str:
    root = get_root(category)
    src = (root / rel_path).resolve()
    if not is_within_dir(src, root) or not src.is_file():
        raise ValueError("Invalid source path")
    clean = Path(new_name.strip()).name
    if not clean or ".." in clean:
        raise ValueError("Invalid new name")
    if not Path(clean).suffix:
        clean = clean + src.suffix
    dest = (src.parent / clean).resolve()
    if not is_within_dir(dest, root):
        raise ValueError("Invalid destination")
    src.rename(dest)
    return dest.relative_to(root).as_posix()


def resolve_media_path(category: str, rel_path: str):
    root = get_root(category)
    target = (root / rel_path).resolve()
    if not is_within_dir(target, root) or not target.is_file():
        return None, None
    mime, _ = mimetypes.guess_type(str(target))
    return target, mime or "application/octet-stream"
