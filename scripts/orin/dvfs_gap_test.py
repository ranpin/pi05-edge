import os
import statistics
import time

import numpy as np

from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

CKPT = "/openpi_cache/openpi-assets/checkpoints/pi05_libero_pytorch"
pipe = Pi05TorchFrontendRtx(
    CKPT, num_views=2, num_steps=10, vision_pool_factor=1,
    vision_num_layers=27, cache_frames=1, use_cuda_graph=True,
    state_prompt_mode="fixed",
)
d = np.load("/FlashRT/real_obs_task1.npz")
n = len([k for k in d.files if k.startswith("img")])
calib = [{"image": d[f"img{i}"], "wrist_image": d[f"wrist{i}"]} for i in range(n)]
pipe.set_prompt("pick up the black bowl next to the ramekin and place it on the plate")
pipe.calibrate_with_real_data(calib)
obs = {"image": d["img0"], "wrist_image": d["wrist0"]}


def run(gap_ms, reps=15):
    for _ in range(4):
        pipe.infer(obs)
    ts = []
    for _ in range(reps):
        if gap_ms:
            time.sleep(gap_ms / 1000.0)
        t0 = time.perf_counter()
        pipe.infer(obs)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * len(ts)) - 1], ts[0]


for g in (0, 150, 250, 500):
    p50, p95, mn = run(g)
    print(f"gap={g:4d}ms  p50={p50:7.1f}  p95={p95:7.1f}  min={mn:7.1f}", flush=True)
print("DVFS_TEST_DONE")
