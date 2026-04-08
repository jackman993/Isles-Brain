"""
將 DWI + bval + bvec 轉成 dti_tracts.json（給 dti_viewer.html 使用）。
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.direction import DeterministicMaximumDirectionGetter
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.dti import TensorModel
from dipy.tracking import utils
from dipy.tracking.local_tracking import LocalTracking
from dipy.tracking.stopping_criterion import ThresholdStoppingCriterion
from dipy.tracking.streamline import Streamlines
from dipy.data import get_sphere


def resample_streamline(sl: np.ndarray, n_points: int) -> np.ndarray:
    diffs = np.diff(sl, axis=0)
    dists = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    total = float(dists[-1])
    if total <= 1e-8:
        return np.repeat(sl[:1], n_points, axis=0)
    target = np.linspace(0.0, total, n_points)
    out = np.zeros((n_points, 3), dtype=np.float32)
    for i, t in enumerate(target):
        idx = int(np.searchsorted(dists, t))
        idx = int(np.clip(idx, 1, len(dists) - 1))
        t0, t1 = dists[idx - 1], dists[idx]
        frac = (t - t0) / (t1 - t0 + 1e-8)
        out[i] = sl[idx - 1] + frac * (sl[idx] - sl[idx - 1])
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="建立 dti_tracts.json。")
    parser.add_argument("--dwi", required=True, help="DWI NIfTI 檔案路徑 (.nii 或 .nii.gz)")
    parser.add_argument("--bval", required=True, help="bval 檔案路徑")
    parser.add_argument("--bvec", required=True, help="bvec 檔案路徑")
    parser.add_argument("--out", default="./dti_tracts.json", help="輸出 JSON 路徑")
    parser.add_argument("--fa-seed", type=float, default=0.40, help="種子點 FA 閾值")
    parser.add_argument("--fa-stop", type=float, default=0.20, help="追蹤停止 FA 閾值")
    parser.add_argument("--min-len-mm", type=float, default=40.0, help="最短纖維長度 (mm)")
    parser.add_argument("--max-fibers", type=int, default=3000, help="最多輸出纖維數")
    parser.add_argument("--max-pts", type=int, default=60, help="每條纖維最多保留點數")
    parser.add_argument("--seed-density", type=int, default=1, help="種子密度")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dwi_path = Path(args.dwi).resolve()
    bval_path = Path(args.bval).resolve()
    bvec_path = Path(args.bvec).resolve()
    out_path = Path(args.out).resolve()

    print(f"[載入] DWI: {dwi_path}")
    img = nib.load(str(dwi_path))
    data = img.get_fdata()
    affine = img.affine
    bvals, bvecs = read_bvals_bvecs(str(bval_path), str(bvec_path))
    gtab = gradient_table(bvals, bvecs)
    print(f"[資訊] 資料大小: {data.shape}")

    print("[處理] 擬合 DTI...")
    tenfit = TensorModel(gtab).fit(data)
    fa = tenfit.fa
    evecs = tenfit.evecs

    print("[處理] 建立方向 PMF...")
    sphere = get_sphere("repulsion724")
    ev0 = evecs[..., 0]
    ev0_flat = ev0.reshape(-1, 3)
    dots = np.abs(ev0_flat @ sphere.vertices.T)
    best = np.argmax(dots, axis=1)
    pmf = np.zeros((len(ev0_flat), len(sphere.vertices)), dtype=np.float32)
    pmf[np.arange(len(ev0_flat)), best] = 1.0
    pmf = pmf.reshape(*ev0.shape[:3], len(sphere.vertices))
    pmf[fa < args.fa_stop] = 0.0

    print("[處理] 纖維追蹤...")
    dg = DeterministicMaximumDirectionGetter.from_pmf(
        pmf, max_angle=30.0, sphere=sphere, pmf_threshold=0.1
    )
    stopping = ThresholdStoppingCriterion(fa, args.fa_stop)
    seeds = utils.seeds_from_mask(fa > args.fa_seed, affine, density=args.seed_density)
    print(f"[資訊] 種子點: {len(seeds):,}")

    streamlines = Streamlines(
        LocalTracking(
            dg,
            stopping,
            seeds,
            affine,
            step_size=0.5,
            return_all=False,
        )
    )
    print(f"[資訊] 原始纖維: {len(streamlines):,}")

    long_sl = []
    for s in streamlines:
        if len(s) < 5:
            continue
        sl_len = float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)))
        if sl_len >= args.min_len_mm:
            long_sl.append(s)
    print(f"[資訊] 有效纖維(>{args.min_len_mm} mm): {len(long_sl):,}")

    selected = long_sl[: args.max_fibers]
    print(f"[處理] 輸出纖維: {len(selected):,}（每條最多 {args.max_pts} 點）")

    fibers_out = []
    for sl in selected:
        n_pts = min(args.max_pts, len(sl))
        rs = resample_streamline(np.asarray(sl), n_pts)

        tg = np.zeros_like(rs)
        tg[1:-1] = rs[2:] - rs[:-2]
        tg[0] = rs[1] - rs[0]
        tg[-1] = rs[-1] - rs[-2]
        tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-8
        colors = np.abs(tg)

        fibers_out.append(
            {
                "pts": np.round(rs, 3).tolist(),
                "colors": np.round(colors, 3).tolist(),
            }
        )

    out = {
        "source": "custom_dwi",
        "n_fibers": len(fibers_out),
        "fibers": fibers_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))

    size_mb = out_path.stat().st_size / 1e6
    print(f"[完成] {out_path}")
    print(f"[完成] 大小: {size_mb:.2f} MB, 纖維數: {len(fibers_out):,}")


if __name__ == "__main__":
    main()
