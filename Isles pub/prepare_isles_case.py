"""
整理 ISLES 個案為可視化輸入（切片 + 病灶 overlay）。

輸出：
  - manifest.json
  - slices/dwi_XXXX.png
  - slices/adc_XXXX.png
  - slices/msk_XXXX.png
  - viewer.html

範例：
  python prepare_isles_case.py
  python prepare_isles_case.py --case-id sub-strokecase0010 --session ses-0001
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import nibabel as nib
except ImportError as exc:
    raise SystemExit("缺少套件 nibabel，請先執行：python -m pip install nibabel") from exc

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("缺少套件 numpy，請先執行：python -m pip install numpy") from exc

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit("缺少套件 pillow，請先執行：python -m pip install pillow") from exc


def _norm_to_u8(vol: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(vol.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.percentile(v, 1.0)
    hi = np.percentile(v, 99.0)
    if hi <= lo:
        hi = lo + 1e-6
    x = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _save_gray_png(arr_u8: np.ndarray, path: Path) -> None:
    Image.fromarray(arr_u8, mode="L").save(path)


def _save_overlay_png(base_u8: np.ndarray, mask_u8: np.ndarray, path: Path) -> None:
    # base: HxW grayscale, mask: HxW (0/255)
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.uint8)
    lesion = mask_u8 > 0
    # 病灶位置疊紅色
    rgb[lesion, 0] = 255
    rgb[lesion, 1] = (rgb[lesion, 1] * 0.35).astype(np.uint8)
    rgb[lesion, 2] = (rgb[lesion, 2] * 0.35).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def _make_viewer_html(path: Path, title: str) -> None:
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    body {{
      margin: 0; background: #111; color: #eee; font-family: Arial, sans-serif;
      display: grid; grid-template-rows: auto 1fr; height: 100vh;
    }}
    #ui {{
      padding: 10px; background: #1b1b1b; border-bottom: 1px solid #333;
      display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    }}
    #panel {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 8px; }}
    .card {{ background: #171717; border: 1px solid #333; border-radius: 6px; padding: 8px; }}
    img {{ width: 100%; height: auto; image-rendering: pixelated; }}
    .label {{ font-size: 12px; color: #bbb; margin-bottom: 6px; }}
  </style>
</head>
<body>
  <div id="ui">
    <b>ISLES 病灶切片檢視</b>
    <span id="meta"></span>
    <label>Slice: <input id="slice" type="range" min="0" max="0" value="0" /></label>
    <span id="sliceText">0</span>
  </div>
  <div id="panel">
    <div class="card">
      <div class="label">DWI + Lesion Overlay</div>
      <img id="imgDwi" alt="dwi overlay" />
    </div>
    <div class="card">
      <div class="label">ADC + Lesion Overlay</div>
      <img id="imgAdc" alt="adc overlay" />
    </div>
  </div>
  <script>
    async function main() {{
      const res = await fetch("manifest.json");
      const mf = await res.json();
      document.getElementById("meta").textContent =
        `Case: ${{mf.case_id}} | Session: ${{mf.session}} | Shape: ${{mf.shape.join("x")}}`;
      const slider = document.getElementById("slice");
      slider.max = String(mf.n_slices - 1);
      const dwiImg = document.getElementById("imgDwi");
      const adcImg = document.getElementById("imgAdc");
      const sliceText = document.getElementById("sliceText");
      function setSlice(i) {{
        const idx = String(i).padStart(4, "0");
        dwiImg.src = `slices/dwi_${{idx}}.png`;
        adcImg.src = `slices/adc_${{idx}}.png`;
        sliceText.textContent = String(i);
      }}
      slider.addEventListener("input", () => setSlice(Number(slider.value)));
      setSlice(0);
    }}
    main();
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="準備 ISLES 個案切片與病灶 overlay。")
    parser.add_argument(
        "--isles-root",
        default="./data_sources/isles/data/isles2022/ISLES-2022",
        help="ISLES-2022 根目錄",
    )
    parser.add_argument("--case-id", default="sub-strokecase0001", help="案例 ID")
    parser.add_argument("--session", default="ses-0001", help="session ID")
    parser.add_argument(
        "--out-dir",
        default="./prepared",
        help="輸出根目錄（會建立 case 子目錄）",
    )
    args = parser.parse_args()

    root = Path(args.isles_root).resolve()
    case_id = args.case_id
    session = args.session
    out_case = Path(args.out_dir).resolve() / f"{case_id}_{session}"
    out_slices = out_case / "slices"
    out_slices.mkdir(parents=True, exist_ok=True)

    dwi_path = root / case_id / session / "dwi" / f"{case_id}_{session}_dwi.nii.gz"
    adc_path = root / case_id / session / "dwi" / f"{case_id}_{session}_adc.nii.gz"
    msk_path = root / "derivatives" / case_id / session / f"{case_id}_{session}_msk.nii.gz"

    if not dwi_path.exists():
        raise FileNotFoundError(f"找不到 DWI：{dwi_path}")
    if not adc_path.exists():
        raise FileNotFoundError(f"找不到 ADC：{adc_path}")
    if not msk_path.exists():
        raise FileNotFoundError(f"找不到病灶標註：{msk_path}")

    print(f"[載入] {case_id} {session}")
    dwi = nib.load(str(dwi_path)).get_fdata()
    adc = nib.load(str(adc_path)).get_fdata()
    msk = nib.load(str(msk_path)).get_fdata()

    # DWI 若是 4D，先取第一個 volume
    if dwi.ndim == 4:
        dwi = dwi[..., 0]
    if adc.ndim == 4:
        adc = adc[..., 0]
    if msk.ndim == 4:
        msk = msk[..., 0]

    if dwi.shape != adc.shape or dwi.shape != msk.shape:
        raise ValueError(f"shape 不一致: dwi={dwi.shape}, adc={adc.shape}, msk={msk.shape}")

    dwi_u8 = _norm_to_u8(dwi)
    adc_u8 = _norm_to_u8(adc)
    msk_u8 = (msk > 0).astype(np.uint8) * 255

    n_slices = dwi_u8.shape[2]
    lesion_slices = 0
    for z in range(n_slices):
        idx = f"{z:04d}"
        dwi_sl = np.flipud(dwi_u8[:, :, z].T)
        adc_sl = np.flipud(adc_u8[:, :, z].T)
        msk_sl = np.flipud(msk_u8[:, :, z].T)
        _save_overlay_png(dwi_sl, msk_sl, out_slices / f"dwi_{idx}.png")
        _save_overlay_png(adc_sl, msk_sl, out_slices / f"adc_{idx}.png")
        _save_gray_png(msk_sl, out_slices / f"msk_{idx}.png")
        if np.any(msk_sl > 0):
            lesion_slices += 1

    manifest = {
        "case_id": case_id,
        "session": session,
        "shape": [int(dwi_u8.shape[0]), int(dwi_u8.shape[1]), int(dwi_u8.shape[2])],
        "n_slices": int(n_slices),
        "lesion_slices": int(lesion_slices),
        "inputs": {
            "dwi": str(dwi_path),
            "adc": str(adc_path),
            "msk": str(msk_path),
        },
    }
    (out_case / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _make_viewer_html(out_case / "viewer.html", f"ISLES Viewer - {case_id}")

    print(f"[完成] 輸出資料夾：{out_case}")
    print(f"[完成] 切片數：{n_slices}，含病灶切片：{lesion_slices}")
    print("[提示] 啟動本機伺服器後開啟 viewer.html")


if __name__ == "__main__":
    main()
