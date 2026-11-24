"""离线分析：逐帧像素变化统计（方案 B 门控信号的前置侦察）。

输入：CAPTURE_DIR/task{id}/ep*_t*.npz（含 img, wrist 224x224 uint8）
输出：每个 task 的逐帧指标 + 汇总，用于判断「静态帧占比」与门控阈值范围。

指标（对 agentview img，必要时也统计 wrist）：
- mad: 与上一帧的平均绝对差 (0-255)
- patch_cos_static_frac: 16x16 patch 内像素余弦相似度 > 0.996 的比例（VLA-Cache 口径）
- maxabs: 最大绝对差
用法：python analyze_frames.py <capture_dir> [--patch 16] [--tau 0.996]
"""
import argparse
import glob
import json
import os

import numpy as np


def patch_cos_frac(a, b, patch, tau):
    h, w, _ = a.shape
    a = a.reshape(h // patch, patch, w // patch, patch, 3).transpose(0, 2, 4, 1, 3)
    b = b.reshape(h // patch, patch, w // patch, patch, 3).transpose(0, 2, 4, 1, 3)
    a = a.reshape(-1, patch * patch * 3).astype(np.float32)
    b = b.reshape(-1, patch * patch * 3).astype(np.float32)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / np.maximum(na * nb, 1e-6)
    return float((cos > tau).mean()), cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.996)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.capture_dir, "task*", "ep*_t*.npz")))
    by_task = {}
    for f in files:
        task = os.path.basename(os.path.dirname(f))
        by_task.setdefault(task, []).append(f)

    summary = {}
    for task in sorted(by_task):
        rows = []
        prev = None
        for f in sorted(by_task[task]):
            d = np.load(f)
            img = d["img"]
            if prev is not None:
                diff = np.abs(img.astype(np.int16) - prev.astype(np.int16))
                frac, cos = patch_cos_frac(prev, img, args.patch, args.tau)
                rows.append({
                    "file": os.path.basename(f),
                    "mad": float(diff.mean()),
                    "maxabs": int(diff.max()),
                    "patch_static_frac": frac,
                    "patch_cos_median": float(np.median(cos)),
                })
            prev = img
        mads = np.array([r["mad"] for r in rows])
        fracs = np.array([r["patch_static_frac"] for r in rows])
        summary[task] = {
            "n_frames": len(by_task[task]),
            "mad_p10": float(np.percentile(mads, 10)),
            "mad_p50": float(np.percentile(mads, 50)),
            "mad_p90": float(np.percentile(mads, 90)),
            "static_frac_p10": float(np.percentile(fracs, 10)),
            "static_frac_p50": float(np.percentile(fracs, 50)),
        }
        print(f"== {task}  frames={len(by_task[task])}")
        print(f"   MAD p10/p50/p90 = {summary[task]['mad_p10']:.2f} / "
              f"{summary[task]['mad_p50']:.2f} / {summary[task]['mad_p90']:.2f}")
        print(f"   static patch frac p10/p50 = "
              f"{summary[task]['static_frac_p10']:.3f} / {summary[task]['static_frac_p50']:.3f}")
        # 每个阈值下的「复用率」（MAD < τ 的帧比例）
        for tau in (0.5, 1.0, 2.0, 4.0, 8.0):
            print(f"   reuse@MAD<{tau}: {float((mads < tau).mean()):.2f}", end="")
        print()
        out = os.path.join(args.capture_dir, f"analysis_{task}.json")
        with open(out, "w") as fh:
            json.dump({"summary": summary[task], "rows": rows}, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
