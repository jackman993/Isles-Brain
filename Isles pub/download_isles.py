"""
下載 ISLES 資料集（含病灶標註）並完成解壓與目錄整理。

範例（單指令）：
  python download_isles.py

可選參數：
  python download_isles.py --url "<你的ISLES檔案URL>" --filename "isles.zip"
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path


DEFAULT_URL = "https://zenodo.org/records/7960856/files/ISLES-2022.zip?download=1"
DEFAULT_FILENAME = "ISLES-2022.zip"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def detect_total_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req) as resp:
            length = resp.headers.get("Content-Length")
            if length:
                return int(length)
    except Exception:
        return None
    return None


def human_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def download_with_resume(url: str, dst: Path) -> None:
    existing = dst.stat().st_size if dst.exists() else 0
    total = detect_total_size(url)

    headers = {}
    mode = "wb"
    if existing > 0 and total and existing < total:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"[續傳] 已有 {human_mb(existing)}，繼續下載...")
    elif existing > 0 and total and existing >= total:
        print(f"[略過] 檔案已存在且大小完整：{dst}")
        return
    elif existing > 0:
        print(f"[提示] 已有部分檔案 {human_mb(existing)}，嘗試續傳...")
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, dst.open(mode) as out:
        downloaded = existing
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded * 100 / total
                print(f"\r[下載] {pct:6.2f}% ({human_mb(downloaded)} / {human_mb(total)})", end="")
            else:
                print(f"\r[下載] {human_mb(downloaded)}", end="")
    print()
    print(f"[完成] 下載完成：{dst}")


def safe_extract_zip(zf: zipfile.ZipFile, target_dir: Path) -> None:
    base = target_dir.resolve()
    for m in zf.infolist():
        out = (target_dir / m.filename).resolve()
        if not str(out).startswith(str(base)):
            raise RuntimeError(f"偵測到不安全路徑：{m.filename}")
    zf.extractall(target_dir)


def safe_extract_tar(tf: tarfile.TarFile, target_dir: Path) -> None:
    base = target_dir.resolve()
    for m in tf.getmembers():
        out = (target_dir / m.name).resolve()
        if not str(out).startswith(str(base)):
            raise RuntimeError(f"偵測到不安全路徑：{m.name}")
    tf.extractall(target_dir)


def extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    if extract_dir.exists() and any(extract_dir.iterdir()):
        print(f"[略過] 解壓目錄已存在：{extract_dir}")
        return extract_dir

    ensure_dir(extract_dir)
    name = archive_path.name.lower()
    print(f"[解壓] {archive_path.name} -> {extract_dir}")

    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            safe_extract_zip(zf, extract_dir)
    elif name.endswith(".tar") or name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:*") as tf:
            safe_extract_tar(tf, extract_dir)
    else:
        raise ValueError(f"不支援的壓縮格式：{archive_path.suffix}")

    print(f"[完成] 解壓完成：{extract_dir}")
    return extract_dir


def organize_layout(root_dir: Path, extract_dir: Path, archive_path: Path) -> None:
    raw_dir = root_dir / "raw"
    data_dir = root_dir / "data"
    ensure_dir(raw_dir)
    ensure_dir(data_dir)

    # 把原始壓縮檔移到 raw/
    raw_archive_path = raw_dir / archive_path.name
    if archive_path.resolve() != raw_archive_path.resolve():
        if raw_archive_path.exists():
            raw_archive_path.unlink()
        shutil.move(str(archive_path), str(raw_archive_path))
        print(f"[整理] 壓縮檔移至：{raw_archive_path}")
    else:
        print(f"[整理] 壓縮檔已在 raw/：{raw_archive_path}")

    # 把解壓內容放到 data/isles2022/
    final_data_dir = data_dir / "isles2022"
    if final_data_dir.exists():
        print(f"[整理] 目標資料夾已存在：{final_data_dir}")
        return
    shutil.move(str(extract_dir), str(final_data_dir))
    print(f"[整理] 解壓資料移至：{final_data_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="下載、解壓、整理 ISLES 資料集")
    parser.add_argument("--url", default=DEFAULT_URL, help="資料集下載連結")
    parser.add_argument("--filename", default=DEFAULT_FILENAME, help="下載檔名")
    parser.add_argument(
        "--root-dir",
        default="./data_sources/isles",
        help="資料集根目錄（預設：./data_sources/isles）",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="只下載不解壓",
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir).resolve()
    ensure_dir(root_dir)
    archive_path = root_dir / args.filename
    extract_dir = root_dir / "_extract_tmp"

    print(f"目標資料夾：{root_dir}")
    print(f"下載 URL：{args.url}")
    download_with_resume(args.url, archive_path)

    if args.skip_extract:
        print("[結束] 已完成下載（依參數略過解壓）。")
        return

    extracted = extract_archive(archive_path, extract_dir)
    organize_layout(root_dir, extracted, archive_path)

    print("\n[完成] ISLES 已準備好。")
    print(f"  - 壓縮檔：{root_dir / 'raw'}")
    print(f"  - 資料目錄：{root_dir / 'data' / 'isles2022'}")


if __name__ == "__main__":
    main()
