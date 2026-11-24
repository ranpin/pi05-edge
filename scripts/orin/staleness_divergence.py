"""方案B 可行性核心实验：stale 视觉 prefix 的动作漂移 vs 陈旧帧数/像素变化。

做法（BF16，避免 INT8 混淆）：
  1) 参考 pass：每帧强制全量推理（fresh prefix），固定 noise。
  2) stale pass：在第 a 帧做一次全量（锚点），随后 a+1..a+S 帧全部 decode-only
     （跳过 vision+encoder，复用锚点 encoder K/V），同 noise。
  3) 每对 (a, s) 计算动作漂移：raw action 的 cosine / MAE，及锚点帧到当前帧的像素 MAD。

输出 JSONL 一行一个 (anchor, s)。
"""
import glob
import json
import os
import statistics
import time

import numpy as np

from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

CKPT = "/openpi_cache/openpi-assets/checkpoints/pi05_libero_pytorch"
CAP = os.environ["CAPTURE_DIR"]
TASK = os.environ.get("CAP_TASK", "task0")
PROMPT = os.environ["CAP_PROMPT"]
OUT = os.environ.get("OUT_JSONL", "/FlashRT/staleness_divergence.jsonl")
MAX_S = int(os.environ.get("MAX_S", "10"))
ANCHOR_EVERY = int(os.environ.get("ANCHOR_EVERY", "5"))
NOISE_SEED = 0
CHUNK, DIM = 10, 32

pipe = Pi05TorchFrontendRtx(
    CKPT, num_views=2, num_steps=10, vision_pool_factor=1,
    vision_num_layers=27, cache_frames=2, use_cuda_graph=True,
    state_prompt_mode="fixed", denoise_trace=True,
)
files = sorted(glob.glob(os.path.join(CAP, TASK, "ep*_t*.npz")))
obs = []
for f in files:
    d = np.load(f)
    obs.append({"image": d["img"], "wrist_image": d["wrist"]})
print(f"loaded {len(obs)} frames from {CAP}/{TASK}", flush=True)

calib = obs[:24] if len(obs) >= 24 else obs
pipe.set_prompt(PROMPT)
pipe.calibrate_with_real_data(calib)

_orig = pipe._use_full_pipeline_for_next_frame


def force_mode(full: bool):
    def f():
        pipe._frame_count += 1
        return full
    pipe._use_full_pipeline_for_next_frame = f


rng = np.random.RandomState(NOISE_SEED)
noises = [rng.randn(CHUNK, DIM).astype(np.float32) for _ in range(len(obs))]


def act(i):
    r = pipe.infer(obs[i], noise=noises[i])
    return np.asarray(r["raw_actions"], dtype=np.float32)


# ---- pass 1: reference (always full) ----
force_mode(True)
t0 = time.perf_counter()
ref = [act(i) for i in range(len(obs))]
full_ms = (time.perf_counter() - t0) * 1000 / len(obs)
print(f"reference pass done: {len(obs)} frames, {full_ms:.1f} ms/frame", flush=True)

# ---- pass 2: anchor + decode-only ----
force_mode(False)
rows = []
dec_ms_all = []
for a in range(0, len(obs), ANCHOR_EVERY):
    force_mode(True)
    t0 = time.perf_counter()
    _ = act(a)
    anchor_ms = (time.perf_counter() - t0) * 1000
    force_mode(False)
    for s in range(0, MAX_S + 1):
        i = a + s
        if i >= len(obs):
            break
        t0 = time.perf_counter()
        out = act(i) if s > 0 else ref[a]
        if s > 0:
            dec_ms_all.append((time.perf_counter() - t0) * 1000)
        r = ref[i].ravel()
        o = out.ravel()
        cos = float(np.dot(r, o) / max(np.linalg.norm(r) * np.linalg.norm(o), 1e-12))
        mae = float(np.abs(r - o).mean())
        diff = np.abs(obs[i]["image"].astype(np.int16) - obs[a]["image"].astype(np.int16))
        rows.append({
            "task": TASK, "anchor": a, "frame": i, "staleness": s,
            "cos": cos, "mae": mae,
            "pix_mad": float(diff.mean()), "anchor_ms": anchor_ms,
        })
    print(f"anchor {a} done (staleness 0..{min(MAX_S, len(obs)-1-a)})", flush=True)

with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print(f"full_ms/avg={full_ms:.1f}  decode_ms/avg={statistics.mean(dec_ms_all):.1f}  n={len(dec_ms_all)}")
for s in range(0, MAX_S + 1):
    rs = [r for r in rows if r["staleness"] == s]
    if rs:
        print(f"s={s:2d}  cos_mean={statistics.mean(x['cos'] for x in rs):.4f}  "
              f"mae_mean={statistics.mean(x['mae'] for x in rs):.5f}  "
              f"pix_mad_mean={statistics.mean(x['pix_mad'] for x in rs):.2f}")
print("STALENESS_DONE")
