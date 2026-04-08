"""
TDI neuron 專案：第一步下載 DTI/DWI 資料。

預設下載 DIPY 的 Stanford HARDI（真實掃描的公開示範資料）。
"""

import argparse
import os
import shutil
from pathlib import Path


def ensure_dependency(name: str) -> None:
    try:
        __import__(name)
    except ImportError as exc:
        raise SystemExit(
            f"缺少套件：{name}\n"
            f"請先執行：python -m pip install {name}"
        ) from exc


def copy_if_exists(src: str, dst: Path) -> None:
    if src and os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"[完成] 複製：{dst}")
    else:
        print(f"[略過] 找不到檔案：{src}")


def download_stanford_hardi(out_dir: Path) -> None:
    from dipy.data import read_stanford_hardi

    print("[下載] Stanford HARDI（DIPY）...")
    img, gtab = read_stanford_hardi()

    # DIPY 下載後會有實際檔案路徑
    nifti_path = img.get_filename()
    bval_path = getattr(gtab, "bvals_path", None)
    bvec_path = getattr(gtab, "bvecs_path", None)

    if bval_path is None or bvec_path is None:
        # 後備：從 nifti 同層找常見命名
        if nifti_path:
            base_dir = Path(nifti_path).parent
            cand_bval = base_dir / "HARDI150.bval"
            cand_bvec = base_dir / "HARDI150.bvec"
            bval_path = str(cand_bval) if cand_bval.exists() else None
            bvec_path = str(cand_bvec) if cand_bvec.exists() else None

    out_dir.mkdir(parents=True, exist_ok=True)

    if nifti_path and os.path.exists(nifti_path):
        copy_if_exists(nifti_path, out_dir / "dwi.nii.gz")
    else:
        print("[錯誤] 無法取得 NIfTI 路徑。")

    copy_if_exists(bval_path, out_dir / "dwi.bval")
    copy_if_exists(bvec_path, out_dir / "dwi.bvec")

    print("\n[完成] 請確認以下檔案存在：")
    print(f"  - {out_dir / 'dwi.nii.gz'}")
    print(f"  - {out_dir / 'dwi.bval'}")
    print(f"  - {out_dir / 'dwi.bvec'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="下載 TDI neuron 用 DTI/DWI 資料。")
    parser.add_argument(
        "--source",
        default="stanford_hardi",
        choices=["stanford_hardi"],
        help="資料來源（目前先提供 stanford_hardi）",
    )
    parser.add_argument(
        "--out-dir",
        default="./data/stanford_hardi",
        help="輸出資料夾（預設：./data/stanford_hardi）",
    )
    args = parser.parse_args()

    ensure_dependency("dipy")

    out_dir = Path(args.out_dir).resolve()
    print(f"目標資料夾：{out_dir}")

    if args.source == "stanford_hardi":
        download_stanford_hardi(out_dir)


if __name__ == "__main__":
    main()
