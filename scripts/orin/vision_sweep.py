"""vision 旋钮侦察：vision_num_layers / vision_pool_factor 的延迟-动作余弦（代理指标）。

env: VL_LAYERS(1..27) VL_POOL(1,2,4) OUT_NPY
输出 60 帧 task1（与 acts_bf16_t.npy 同帧同噪声）的 raw actions + 延迟。
"""
import glob
import os
import time

import numpy as np

from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

CKPT = "/openpi_cache/openpi-assets/checkpoints/pi05_libero_pytorch"
CAP = "/FlashRT/capture_frames/task1"
LAYERS = int(os.environ.get("VL_LAYERS", "27"))
POOL = int(os.environ.get("VL_POOL", "1"))
OUT = os.environ["OUT_NPY"]
PROMPT = "pick up the black bowl next to the ramekin and place it on the plate"

files = sorted(glob.glob(os.path.join(CAP, "ep*_t*.npz")))[:60]
obs = []
for f in files:
    d = np.load(f)
    obs.append({"image": d["img"], "wrist_image": d["wrist"]})

pipe = Pi05TorchFrontendRtx(
    CKPT, num_views=2, num_steps=10, vision_pool_factor=POOL,
    vision_num_layers=LAYERS, cache_frames=1, use_cuda_graph=True,
    state_prompt_mode="fixed", denoise_trace=True,
)
pipe.set_prompt(PROMPT)
pipe.calibrate([obs[0]])

acts, ts = [], []
for i, o in enumerate(obs):
    noise = np.random.RandomState(1000 + i).randn(10, 32).astype(np.float32)
    t0 = time.perf_counter()
    acts.append(np.asarray(pipe.infer(o, noise=noise)["raw_actions"], dtype=np.float32))
    ts.append((time.perf_counter() - t0) * 1000.0)
np.save(OUT, np.stack(acts))
ts = np.array(ts)
print(f"layers={LAYERS} pool={POOL}  p50={np.median(ts):.1f} min={ts.min():.1f}", flush=True)
print("VISION_SWEEP_DONE")
