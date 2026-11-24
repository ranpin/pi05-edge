"""用已捕获帧计算更细的门控信号，并与动作漂移对齐评估前沿。

对每个 (anchor a, frame i) 样本：
  - mad_full: 全帧 MAD（已在 jsonl 中）
  - mad_wrist: wrist 视角 MAD
  - static_frac / max_patch_mad: 16x16 patch 静态比例、最大 patch MAD
再评估各信号阈值下的 (reuse, cos) 前沿，与盲目轮换对照。
"""
import glob
import json
import os

import numpy as np

CAP = "/tmp/cap"
PATCH = 16


def load_frames(task):
    files = sorted(glob.glob(os.path.join(CAP, task, "ep*_t*.npz")))
    return [np.load(f) for f in files]


def metrics(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mad = float(d.mean())
    h, w, _ = a.shape
    dm = d.reshape(h // PATCH, PATCH, w // PATCH, PATCH, 3).mean(axis=(1, 3, 4))
    static_frac = float((dm < 8.0).mean())  # patch 平均绝对差 < 8 视为静态
    return mad, float(dm.max()), static_frac


def analyze(task, tau_list):
    imgs = load_frames(task)
    rows = [json.loads(l) for l in open(f"/tmp/staleness_div_{task}.jsonl")]
    out = []
    for r in rows:
        a, i = r["anchor"], r["frame"]
        mad_w, maxp, sf = metrics(imgs[a]["wrist"], imgs[i]["wrist"])
        _, maxp_img, sf_img = metrics(imgs[a]["img"], imgs[i]["img"])
        out.append(dict(r, mad_wrist=mad_w, max_patch_wrist=maxp,
                        static_frac_wrist=sf, max_patch_img=maxp_img,
                        static_frac_img=sf_img))
    cos = np.array([r["cos"] for r in out])
    print(f"\n== {task} n={len(out)}")
    for key in ("pix_mad", "mad_wrist", "max_patch_img", "max_patch_wrist"):
        v = np.array([r[key] for r in out])
        sp = np.corrcoef(np.argsort(np.argsort(cos)), np.argsort(np.argsort(v)))[0, 1]
        print(f"  spearman(cos, {key}) = {sp:+.3f}")
    for key, taus in tau_list.items():
        v = np.array([r[key] for r in out])
        higher_better = key.startswith("static_frac")
        line = []
        for t in taus:
            m = v > t if higher_better else v < t
            if m.sum() == 0:
                continue
            line.append(f"τ{'>' if higher_better else '<'}{t}: reuse={m.mean():.2f} "
                        f"cos={cos[m].mean():.3f} p10={np.percentile(cos[m], 10):.3f}")
        print(f"  [{key}] " + " | ".join(line))
    # 盲目轮换参考点
    for s in (1, 2, 3):
        c = np.array([r["cos"] for r in out if r["staleness"] == s])
        if len(c):
            print(f"  blind s={s}: reuse={1 - 1/(s+1):.2f} cos={c.mean():.3f} "
                  f"frac>0.95={(c > 0.95).mean():.2f}")
    with open(f"/tmp/gate_signals_{task}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


taus = {
    "pix_mad": (1.0, 2.0, 3.5),
    "mad_wrist": (1.0, 2.0, 3.5, 6.0),
    "static_frac_img": (0.6, 0.7, 0.8),
    "static_frac_wrist": (0.6, 0.7, 0.8),
}
analyze("task0", taus)
analyze("task1", taus)
